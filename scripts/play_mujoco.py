"""Sim-to-sim: run an exported policy (.npz) in plain MuJoCo, on the Mac, with the same code the robot runs.

    cd ~/git/trotter-isaaclab
    R="uv run --no-project --with mujoco --with numpy --with pyserial --with pynput"
    $R mjpython scripts/play_mujoco.py policies/<name>/model_N.npz    # viewer (macOS needs mjpython)
    $R python scripts/play_mujoco.py policies/<name>/model_N.npz --test    # no viewer: measure every command

The policy, and how its input is put together, come from scripts/pi/pi_policy.py. The servos are modelled as in
training (assets/trotter.py). Unlike Isaac Lab's viewer, this is a different simulator: a policy that only works
in the one it was trained in shows it here.

Drive from the TERMINAL (keep it focused): Up/Down forward and back, Left/Right turn, a/d sidestep, Space stop,
r reset. Trackpad: hold Option and move the pointer (up/down walk, left/right turn, with Shift sidestep).
Push the robot: double-click a part of it in the viewer, then Ctrl+drag (Ctrl+right-drag to pull it).
"""

import argparse
import math
import os
import select
import sys
import termios
import threading
import time
import tty

import mujoco
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts", "pi"))
from pi_policy import ActorInput, GaitClock, GravityFilter, NumpyPolicy  # noqa: E402

PHYSICS_DT, SUBSTEPS = 0.0025, 8  # 20 ms per policy step
STIFFNESS, DAMPING = 5.0, 0.15
# torque [N*m] at stall (70% of the datasheet) and no-load speed [rad/s] of each kind of servo
SERVOS = {"knee": (0.7 * 14.4 * 0.0980665, 11.14), "other": (0.7 * 27.4 * 0.0980665, 9.03)}
FRICTION = 0.75
# noise of training's last stages, either way (--noise)
NOISE = {"imu_ang_vel": 0.5, "imu_lin_acc": 2.0, "joint_pos": 0.02, "joint_vel": 0.5}
LIMIT = np.array([0.4, 0.4, 1.0])  # largest command: forward, left [m/s], turn left [rad/s]


def add_ridges(spec, height: float, size: float = 6.0, cell: float = 0.15):
    """Square tiles of random height up to ``height`` [m] around a flat starting patch."""
    rng = np.random.default_rng(1)
    centres = np.arange(-size / 2, size / 2, cell) + cell / 2
    for x in centres:
        for y in centres:
            h = rng.uniform(0, height)
            if math.hypot(x, y) > 0.4 and h > 0.001:
                shade = 0.3 + 0.5 * h / height
                spec.worldbody.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[cell / 2, cell / 2, h / 2],
                    pos=[x, y, h / 2],
                    rgba=[shade, shade, shade, 1],
                )


class Trotter:
    def __init__(
        self, path: str, delay: int = 0, noise: bool = False, stiffness: float = STIFFNESS, rough: float = 0.0
    ):
        self.policy = NumpyPolicy(path)
        meta = self.policy.meta
        self.actor_input = ActorInput(meta["layout"])
        self.clock = GaitClock(meta)
        self.scale, self.delay, self.noise, self.stiffness = meta["action_scale"], delay, noise, stiffness
        self.rng = np.random.default_rng(0)

        spec = mujoco.MjSpec.from_file(os.path.join(REPO, "trotter_description", "scene.xml"))
        for actuator in list(spec.actuators):  # the XML's own position actuators: the servo model below replaces them
            spec.delete(actuator)
        spec.body("base_link").add_site(name="imu_base")  # training reads the IMU at the base's origin
        if rough:
            add_ridges(spec, rough)
        for name, kind in (("gyro", mujoco.mjtSensor.mjSENS_GYRO), ("accel", mujoco.mjtSensor.mjSENS_ACCELEROMETER)):
            spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu_base")
        self.model = model = spec.compile()
        model.geom_friction[:, 0] = FRICTION
        model.opt.timestep = PHYSICS_DT
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.iterations, model.opt.ls_iterations = 100, 50
        self.data = mujoco.MjData(model)

        joints = [model.joint("joint_" + name) for name in meta["joints"]]
        self.qpos = np.array([j.qposadr[0] for j in joints])
        self.dof = np.array([j.dofadr[0] for j in joints])
        servo = [SERVOS["knee" if "knee" in name else "other"] for name in meta["joints"]]
        self.stall, self.speed = np.array(servo).T
        self.base = model.body("base_link").id
        self.floor = model.geom("floor").id
        self.reset()

    def reset(self):
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        lowest = min(
            (
                model.mesh_vert[model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]]
                @ data.geom_xmat[g].reshape(3, 3).T
                + data.geom_xpos[g]
            )[:, 2].min()
            for g, m in enumerate(model.geom_dataid)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_contype[g]
        )
        data.qpos[2] += 0.003 - lowest  # feet just above the floor
        mujoco.mj_forward(model, data)
        self.actor_input.reset()
        self.clock.reset()
        self.last_action = np.zeros(6)
        self.last_q = data.qpos[self.qpos].copy()
        self.targets = [np.zeros(6)] * self.delay
        # policies with "tilt" get the Pi's tilt reading in place of the accelerometer, from samples at 200 Hz
        self.filter, self.imu_samples, self.substep = GravityFilter(np.zeros(3), np.eye(3)), [], 0
        # it starts upright; the accelerometer can't say so while the robot drops the last millimetres
        self.filter.g = np.array([0.0, 0.0, -1.0])

    def step(self, command, perturb=None):
        """One policy step (20 ms): read the sensors as the robot would, run the policy, move the servos."""
        data = self.data
        q = data.qpos[self.qpos].copy()
        accel = data.sensor("accel").data.copy() if data.time > 0 else np.array([0.0, 0.0, 9.81])
        if self.policy.meta.get("tilt"):
            accel = -9.81 * self.filter.update(self.imu_samples)
            self.imu_samples = []
        command, clock = self.clock(np.asarray(command, dtype=np.float64), SUBSTEPS * PHYSICS_DT)
        reading = {
            "imu_ang_vel": data.sensor("gyro").data.copy(),
            "imu_lin_acc": accel,
            "command": command,
            "gait_clock": clock,
            "joint_pos": q,
            "joint_vel": (q - self.last_q) / (SUBSTEPS * PHYSICS_DT),
            "actions": self.last_action,
        }
        self.last_q = q
        if self.noise:
            for name, amount in NOISE.items():
                reading[name] = reading[name] + self.rng.uniform(-amount, amount, len(reading[name]))
        action = self.policy(self.actor_input(reading)).astype(np.float64)
        self.last_action = action
        self.targets.append(self.scale * action)
        target = self.targets.pop(0)
        for _ in range(SUBSTEPS):
            qd = data.qvel[self.dof]
            torque = self.stiffness * (target - data.qpos[self.qpos]) - DAMPING * qd
            # a DC motor: less torque the faster it already turns that way
            upper = np.minimum(self.stall * (1 - qd / self.speed), self.stall)
            lower = np.maximum(self.stall * (-1 - qd / self.speed), -self.stall)
            data.qfrc_applied[self.dof] = np.clip(torque, lower, upper)
            if perturb is not None:  # the push from the mouse
                data.xfrc_applied[:] = 0
                mujoco.mjv_applyPerturbForce(self.model, data, perturb)
            mujoco.mj_step(self.model, data)
            self.substep += 1
            if self.substep % 2 == 0:
                self.imu_samples.append(
                    {"seq": self.substep, "t": data.time, "ok": True,
                     "gyro": data.sensor("gyro").data.copy(), "accel": data.sensor("accel").data.copy()}
                )  # fmt: skip

    def fallen(self) -> bool:
        """The base touches the floor (what ends an attempt in training), or lies on its side."""
        for contact in self.data.contact:
            a, b = (self.model.geom_bodyid[g] for g in (contact.geom1, contact.geom2))
            if self.base in (a, b) and 0 in (a, b):  # body 0 is the world: the floor and the ridges
                return True
        return self.data.xmat[self.base][8] < 0.3

    def velocity(self) -> np.ndarray:
        """Forward and sideways speed, and turn rate, in the robot's own frame."""
        rotation = self.data.xmat[self.base].reshape(3, 3)
        linear = rotation.T @ self.data.qvel[:3]
        return np.array([linear[0], linear[1], self.data.qvel[5]])


def measure(robot: Trotter):
    commands = {
        "stand": (0, 0, 0),
        "forward": (0.2, 0, 0),
        "back": (-0.2, 0, 0),
        "left": (0, 0.15, 0),
        "right": (0, -0.15, 0),
        "turn left": (0, 0, 0.6),
        "turn right": (0, 0, -0.6),
    }
    print(f"{'command':12s} {'asked':>6s} {'got':>6s}   leg speed [rad/s]  falls in 20 s")
    for name, command in commands.items():
        command = robot.clock(np.array(command, dtype=float), 0.0)[0]  # within what the policy was trained on
        robot.reset()
        speeds, legs, falls = [], [], 0
        for step in range(1000):
            robot.step(command)
            if robot.fallen():
                falls += 1
                robot.reset()
            elif step % 1000 >= 100:
                speeds.append(robot.velocity())
                legs.append(np.abs(robot.data.qvel[robot.dof]).mean())
        axis = int(np.argmax(np.abs(command))) if any(command) else 0
        got = np.mean(speeds, axis=0)[axis] if speeds else float("nan")
        print(
            f"{name:12s} {command[axis]:+6.2f} {got:+6.2f}   {np.mean(legs) if legs else float('nan'):17.2f}  {falls}"
        )


class Keys:
    """The command, from keys typed in the terminal (the viewer's window uses the letters for its own things)."""

    ARROWS = {"A": "up", "B": "down", "C": "right", "D": "left"}
    BINDINGS = {
        "up": (0, 0.1),
        "down": (0, -0.1),
        "a": (1, 0.05),
        "d": (1, -0.05),
        "left": (2, 0.2),
        "right": (2, -0.2),
    }

    def __init__(self):
        self.command, self.reset_asked = np.zeros(3), False
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        threading.Thread(target=self._loop, daemon=True).start()

    def restore(self):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def _char(self, timeout):
        ready = select.select([self.fd], [], [], timeout)[0]
        return os.read(self.fd, 1).decode(errors="ignore") if ready else None

    def _loop(self):
        while True:
            key = self._char(0.1)
            if key == "\x1b" and self._char(0.05) == "[":
                key = self.ARROWS.get(self._char(0.05) or "")
            if key == " ":
                self.command = np.zeros(3)
            elif key == "r":
                self.reset_asked = True
            elif key in self.BINDINGS:
                axis, step = self.BINDINGS[key]
                command = self.command.copy()
                command[axis] = round(float(np.clip(command[axis] + step, -LIMIT[axis], LIMIT[axis])), 2)
                self.command = command
            else:
                continue
            show(self.command)


class Trackpad:
    """Hold Option and move the pointer: a joystick around where it was. Works while the viewer has focus."""

    RADIUS, DEADZONE = 140.0, 0.08  # pointer travel for full stick [pixels]

    def __init__(self, keys: Keys):
        from pynput import keyboard, mouse

        self.keys, self.K = keys, keyboard.Key
        self.mouse, self.origin, self.shift = mouse.Controller(), None, False
        keyboard.Listener(on_press=self._press, on_release=self._release, daemon=True).start()

    def _press(self, key):
        if key in (self.K.alt, self.K.alt_l, self.K.alt_r) and self.origin is None:
            self.origin = self.mouse.position
            self.keys.command = np.zeros(3)  # so that letting go ends in standing
        elif key in (self.K.shift, self.K.shift_l, self.K.shift_r):
            self.shift = True

    def _release(self, key):
        if key in (self.K.alt, self.K.alt_l, self.K.alt_r):
            self.origin = None
        elif key in (self.K.shift, self.K.shift_l, self.K.shift_r):
            self.shift = False

    def command(self):
        origin = self.origin
        if origin is None:
            return self.keys.command
        x, y = self.mouse.position
        side, forward = (
            0.0 if abs(v) < self.DEADZONE else (abs(v) - self.DEADZONE) / (1 - self.DEADZONE) * math.copysign(1, v)
            for v in np.clip([(origin[0] - x) / self.RADIUS, (origin[1] - y) / self.RADIUS], -1, 1)
        )
        stick = np.array([forward, side if self.shift else 0.0, 0.0 if self.shift else side])
        return np.round(stick / max(np.linalg.norm(stick), 1.0) * LIMIT, 2)


def show(command):
    print(
        f"\rforward {command[0]:+.2f} m/s   left {command[1]:+.2f} m/s   turn {command[2]:+.2f} rad/s     ",
        end="",
        flush=True,
    )


def view(robot: Trotter, seconds: float):
    import mujoco.viewer

    keys = Keys() if sys.stdin.isatty() else None
    trackpad = None
    if keys:
        try:
            trackpad = Trackpad(keys)
        except ImportError:
            print("No trackpad joystick (add --with pynput)")
    print(__doc__.split("\n\n")[-1])
    try:
        with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid, viewer.cam.distance, viewer.cam.elevation = robot.base, 1.2, -20
            start = next_step = time.monotonic()
            shown = np.zeros(3)
            while viewer.is_running() and (not seconds or time.monotonic() - start < seconds):
                command = trackpad.command() if trackpad else keys.command if keys else np.zeros(3)
                if not np.array_equal(command, shown):
                    shown = command
                    show(command)
                with viewer.lock():
                    if (keys and keys.reset_asked) or robot.fallen():
                        print("\rreset" + " " * 60)
                        robot.reset()
                        if keys:
                            keys.reset_asked = False
                    robot.step(command, viewer.perturb)
                viewer.sync()
                next_step += SUBSTEPS * PHYSICS_DT
                time.sleep(max(0.0, next_step - time.monotonic()))
    finally:
        if keys:
            keys.restore()
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("policy", help="model_N.npz from scripts/export_policy_npz.py")
    ap.add_argument("--test", action="store_true", help="no viewer: try every command for 20 s and print the result")
    ap.add_argument("--noise", action="store_true", help="add the sensor noise of the last training stages")
    ap.add_argument("--delay", type=int, default=0, help="command delay, in policy steps of 20 ms")
    ap.add_argument(
        "--stiffness", type=float, default=STIFFNESS, help="servo stiffness [N.m/rad] the policy was trained with"
    )
    ap.add_argument(
        "--rough", type=float, nargs="?", const=0.01, default=0.0, help="tiles of random height, up to this [m]"
    )
    ap.add_argument("--seconds", type=float, default=0, help="close the viewer after this long")
    a = ap.parse_args()
    robot = Trotter(a.policy, a.delay, a.noise, a.stiffness, a.rough)
    if a.test:
        measure(robot)
    else:
        view(robot, a.seconds)


if __name__ == "__main__":
    main()
