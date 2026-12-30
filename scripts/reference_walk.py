"""Reference walk for training: Placo (https://github.com/Rhoban/placo) plans it, a web page shows it, physics off.

    cd ~/git/trotter-isaaclab
    R="uv run --no-project --with placo --with mujoco --with numpy python scripts/reference_walk.py"
    $R                                    # then open http://localhost:8090: sliders for the command and the gait
    $R --test                             # no page: check every command
    $R --lift 0.04 --step-time 0.28       # start from other settings
    $R --save                             # write the table of walks that training copies

The robot does not have to balance here: the walk is what the policy will be rewarded for copying.
At zero command it marches on the spot; in training, zero command will mean stand still.
"""

import argparse
import collections
import math
import os
import re
import tempfile
import time

import mujoco
import numpy as np
import placo

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(REPO, "trotter_description", "robot.xml")
DT, REFINE = 0.02, 5  # one frame per policy step, solved in smaller steps
# knees stay bent forwards (at 0 they are already bent 20 degrees); the servos bound the rest [rad]
LIMITS = {"knee": (-0.2, 1.4), "thigh": (-1.2, 1.2), "hip": (-0.8, 0.8)}
LEGS = [f"joint_{joint}_{side}" for side in ("left", "right") for joint in ("thigh", "hip", "knee")]
TABLE = "src/trotter_isaaclab/tasks/velocity/config/trotter/reference_walk.npz"
GAIT = {  # the web page's sliders: label, lowest, highest, step
    "step_time": ("Step time: foot in the air [s]", 0.15, 0.4, 0.01),
    "double_support": ("Time on both feet [share of step]", 0.05, 0.6, 0.05),
    "lift": ("Foot lift [m]", 0.01, 0.06, 0.005),
    "height": ("Body height [m]", 0.215, 0.25, 0.005),
    "width": ("Foot spacing [m]", 0.13, 0.22, 0.01),
    "lean": ("Lean forward [deg]", -10.0, 10.0, 1.0),
}


def sole_points() -> dict:
    """The corners of the soles, from the robot's asset file (which needs Isaac Lab to import)."""
    with open(os.path.join(REPO, "src", "trotter_isaaclab", "assets", "trotter.py")) as f:
        return eval(re.search(r"FOOT_SOLE_POINTS = (\{.*?\n\})", f.read(), re.S).group(1))


def rpy(quat) -> str:
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, quat)
    r = r.reshape(3, 3)
    if abs(r[2, 0]) < 0.999999:
        angles = math.atan2(r[2, 1], r[2, 2]), -math.asin(r[2, 0]), math.atan2(r[1, 0], r[0, 0])
    else:
        angles = math.atan2(-r[1, 2], r[1, 1]), -math.copysign(math.pi / 2, r[2, 0]), 0.0
    return " ".join(f"{a:.9f}" for a in angles)


def xyz(v) -> str:
    return " ".join(f"{a:.9f}" for a in v)


def urdf(model: mujoco.MjModel) -> str:
    """Kinematics and masses of robot.xml, plus the frames Placo wants: trunk, left_foot, right_foot."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    links, joints = [], []

    def fixed(name, parent, pos, quat):
        links.append(f'<link name="{name}"/>')
        joints.append(
            f'<joint name="{name}_fixed" type="fixed"><parent link="{parent}"/><child link="{name}"/>'
            f'<origin xyz="{xyz(pos)}" rpy="{rpy(quat)}"/></joint>'
        )

    for b in range(1, model.nbody):
        body = model.body(b)
        i = body.inertia
        links.append(
            f'<link name="{body.name}"><inertial><origin xyz="{xyz(body.ipos)}" rpy="{rpy(body.iquat)}"/>'
            f'<mass value="{body.mass[0]}"/><inertia ixx="{i[0]}" iyy="{i[1]}" izz="{i[2]}" ixy="0" ixz="0" iyz="0"/>'
            "</inertial></link>"
        )
        if body.parentid[0] == 0:
            continue
        j = model.joint(body.jntadr[0])
        assert body.jntnum[0] == 1 and not j.pos.any(), "expected one joint at each body's origin"
        joints.append(
            f'<joint name="{j.name}" type="revolute"><parent link="{model.body(body.parentid[0]).name}"/>'
            f'<child link="{body.name}"/><origin xyz="{xyz(body.pos)}" rpy="{rpy(body.quat)}"/>'
            f'<axis xyz="{xyz(j.axis)}"/><limit lower="{j.range[0]}" upper="{j.range[1]}" effort="3" velocity="9"/>'
            "</joint>"
        )

    fixed("trunk", "base_link", (0, 0, 0), np.array([1.0, 0, 0, 0]))
    for leg, points in sole_points().items():
        b = model.body(leg).id
        level = np.zeros(4)  # the foot frame is level and faces forward with all joints at 0
        mujoco.mju_negQuat(level, data.xquat[b])
        side = "left" if (data.xpos[b] - data.xpos[1])[1] > 0 else "right"
        fixed(f"{side}_foot", leg, np.mean(points, axis=0), level)
    return f'<?xml version="1.0"?><robot name="trotter">{"".join(links + joints)}</robot>'


class Walk:
    def __init__(self, model: mujoco.MjModel, a: argparse.Namespace):
        self.a = a
        self.folder = tempfile.TemporaryDirectory()  # Placo reads a file
        self.path = os.path.join(self.folder.name, "trotter.urdf")
        with open(self.path, "w") as f:
            f.write(urdf(model))
        self.step_time = a.step_time * (1 + a.double_support)  # one foot's swing, then both on the floor
        self.reset()

    def reset(self):
        self.robot = robot = placo.HumanoidRobot(self.path)
        p = self.parameters = placo.HumanoidParameters()
        p.single_support_duration, p.single_support_timesteps = self.a.step_time, 10
        p.double_support_ratio, p.startend_double_support_ratio = self.a.double_support, 1.5
        p.planned_timesteps = 48
        p.walk_com_height, p.walk_foot_height, p.walk_foot_rise_ratio = self.a.height, self.a.lift, 0.2
        p.walk_trunk_pitch = math.radians(self.a.lean)
        p.foot_length, p.foot_width, p.feet_spacing = 0.053, 0.034, self.a.width
        p.zmp_margin, p.foot_zmp_target_x, p.foot_zmp_target_y = 0.0, 0.0, 0.0
        p.walk_max_dtheta, p.walk_max_dy = 0.5, 0.06
        p.walk_max_dx_forward, p.walk_max_dx_backward = 0.08, 0.08

        self.solver = solver = placo.KinematicsSolver(robot)
        solver.enable_velocity_limits(True)
        solver.enable_joint_limits(True)
        solver.dt = DT / REFINE
        robot.set_velocity_limits(9.0)
        for name in LEGS:
            robot.set_joint_limits(name, *LIMITS[name.split("_")[1]])

        self.tasks = placo.WalkTasks()
        self.tasks.initialize_tasks(solver, robot)
        # with no ankle, the 6 joints can place the feet but not angle them
        self.tasks.left_foot_task.orientation().configure("left_foot_orientation", "soft", 1e-6)
        self.tasks.right_foot_task.orientation().configure("right_foot_orientation", "soft", 1e-6)
        solver.add_regularization_task(1e-6)
        self.tasks.reach_initial_pose(np.eye(4), p.feet_spacing, p.walk_com_height, p.walk_trunk_pitch)

        self.planner = placo.FootstepsPlannerRepetitive(p)
        self.command = np.zeros(3)
        self.planner.configure(0.0, 0.0, 0.0, 5)
        left = placo.flatten_on_floor(robot.get_T_world_left())
        right = placo.flatten_on_floor(robot.get_T_world_right())
        footsteps = self.planner.plan(placo.HumanoidRobot_Side.left, left, right)
        supports = placo.FootstepsPlanner.make_supports(footsteps, 0.0, True, p.has_double_support(), True)
        self.pattern = placo.WalkPatternGenerator(robot, p)
        self.trajectory = self.pattern.plan(supports, robot.com_world(), 0.0)
        self.t = self.last_replan = 0.0

    def set_command(self, command):
        """Forward and sideways speed [m/s] and turn rate [rad/s], as a footstep per step."""
        if not np.array_equal(command, self.command):
            self.command = np.array(command, dtype=float)
            forward, left, turn = self.command * self.step_time
            self.planner.configure(forward, left, turn, 5)

    def tick(self):
        """Advance by one policy step."""
        for k in range(REFINE):
            self.tasks.update_tasks_from_trajectory(self.trajectory, self.t + k * DT / REFINE)
            self.robot.update_kinematics()
            self.solver.solve(True)
        self.robot.update_kinematics()
        self.t += DT
        p = self.parameters
        if self.t - self.last_replan > 5 * p.dt() and self.pattern.can_replan_supports(self.trajectory, self.t):
            supports = self.pattern.replan_supports(self.planner, self.trajectory, self.t, self.last_replan)
            self.trajectory = self.pattern.replan(supports, self.trajectory, self.t)
            self.last_replan = self.t

    def pose(self, model: mujoco.MjModel, data: mujoco.MjData):
        base = self.robot.get_T_world_fbase()
        data.qpos[:3] = base[:3, 3]
        mujoco.mju_mat2Quat(data.qpos[3:7], base[:3, :3].flatten())
        for name in LEGS:
            data.qpos[model.joint(name).qposadr[0]] = self.robot.get_joint(name)
        mujoco.mj_forward(model, data)


def check(walk: Walk, model: mujoco.MjModel):
    commands = {
        "stand": (0, 0, 0),
        "forward": (0.15, 0, 0),
        "back": (-0.15, 0, 0),
        "left": (0, 0.1, 0),
        "right": (0, -0.1, 0),
        "turn left": (0, 0, 0.6),
        "turn right": (0, 0, -0.6),
        "forward+turn": (0.15, 0, 0.6),
    }
    print(
        f"{'command':13s} {'forward':>8s} {'left':>6s} {'turn':>6s} | {'lift':>5s} {'miss':>5s} {'sway':>5s} "
        f"{'sole':>5s} | {'joint speed':>11s}  joint range [deg]: thigh, hip, knee"
    )
    for name, command in commands.items():
        walk.reset()
        walk.set_command(command)
        rows = []
        for _ in range(400):
            walk.tick()
            base = walk.robot.get_T_world_fbase()
            feet = [walk.robot.get_T_world_left(), walk.robot.get_T_world_right()]
            now = walk.t - DT / REFINE  # the instant the solver last aimed for
            planned = [walk.trajectory.get_T_world_left(now), walk.trajectory.get_T_world_right(now)]
            rows.append(
                (
                    base[:3, 3].copy(),
                    math.atan2(base[1, 0], base[0, 0]),
                    [f[2, 3] for f in feet],
                    max(np.linalg.norm(f[:3, 3] - g[:3, 3]) for f, g in zip(feet, planned, strict=True)),
                    max(math.degrees(math.acos(np.clip(f[2, 2], -1, 1))) for f in feet if f[2, 3] < 0.003),
                    [walk.robot.get_joint(n) for n in LEGS],
                )
            )
        rows = rows[100:]  # after it gets going
        position, yaw, lift, miss, sole, q = (np.array(v) for v in zip(*rows, strict=True))
        yaw = np.unwrap(yaw)
        seconds = DT * (len(rows) - 1)
        moved = np.diff(position[:, :2], axis=0)
        c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
        forward = np.sum(c * moved[:, 0] + s * moved[:, 1]) / seconds
        left = np.sum(-s * moved[:, 0] + c * moved[:, 1]) / seconds
        speed = np.abs(np.diff(q, axis=0)).max() / DT
        used = np.degrees(np.abs(q).max(axis=0)).reshape(2, 3).max(axis=0)
        sway = np.ptp(-s * position[:-1, 0] + c * position[:-1, 1]) if not (command[1] or command[2]) else math.nan
        print(
            f"{name:13s} {forward:+8.2f} {left:+6.2f} {(yaw[-1] - yaw[0]) / seconds:+6.2f} | {lift.max() * 100:4.1f}c "
            f"{miss.max() * 1000:3.0f}mm {sway * 100:4.1f}c {sole.max():4.0f}d | {speed:6.1f} rad/s  "
            f"{used[0]:3.0f}, {used[1]:3.0f}, {used[2]:3.0f}"
        )


def save(walk: Walk, path: str):
    """One gait cycle of joint angles and foot contacts for every command on a grid: what training copies."""
    a = walk.a
    cycle = 2 * walk.step_time
    frames = round(cycle / DT)
    assert abs(frames * DT - cycle) < 1e-9, "a cycle must be a whole number of policy steps"
    speeds = [
        np.array(v) for v in ((-0.2, -0.1, 0, 0.1, 0.2), (-0.12, -0.06, 0, 0.06, 0.12), (-0.8, -0.4, 0, 0.4, 0.8))
    ]
    joints = np.zeros((*(len(v) for v in speeds), frames, len(LEGS)), dtype=np.float32)
    contacts = np.zeros((*joints.shape[:3], frames, 2), dtype=np.float32)
    seam = 0.0
    # a cycle starts where both feet land, long after setting off; all walks share the timing
    start = a.step_time * a.double_support * 1.5 + a.step_time + 8 * cycle
    for index in np.ndindex(*joints.shape[:3]):
        walk.reset()
        walk.set_command(np.array([speeds[axis][i] for axis, i in enumerate(index)]))
        while walk.t < start - 1e-9:
            walk.tick()
        for frame in range(frames + 1):
            q = np.array([walk.robot.get_joint(name) for name in LEGS])
            if frame == frames:
                seam = max(seam, np.abs(q - joints[index][0]).max())
                break
            joints[index][frame] = q
            both = walk.trajectory.support_is_both(walk.t)
            side = None if both else str(walk.trajectory.support_side(walk.t))
            contacts[index][frame] = (both or side == "left", both or side == "right")
            walk.tick()
    np.savez_compressed(
        path,
        joints=joints,
        contacts=contacts,
        names=np.array(LEGS),
        forward=speeds[0],
        left=speeds[1],
        turn=speeds[2],
        cycle=cycle,
        settings=np.array([f"{name}={getattr(a, name)}" for name in GAIT]),
    )
    same = np.abs(contacts - contacts[2, 2, 2]).max() == 0
    print(f"saved {path}: {joints.shape[:3]} commands, {frames} frames of {cycle:g} s")
    print(f"same foot timing for all commands: {same}; largest jump from a cycle's end to its start: "
          f"{math.degrees(seam):.1f} deg")  # fmt: skip
    print("feet on the ground (left, right), standing on the spot:", contacts[2, 2, 2].astype(int).T.tolist())


def knee_load(walk: Walk, model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Torque [N*m] on the knee of a leg standing alone: the robot's weight straight up through its sole."""
    feet = {"left": walk.robot.get_T_world_left()[:3, 3], "right": walk.robot.get_T_world_right()[:3, 3]}
    weight = np.array([0.0, 0.0, 9.81 * model.body_subtreemass[1]])
    for side, other in (("left", "right"), ("right", "left")):
        if feet[other][2] > 0.003:
            knee = model.joint(f"joint_knee_{side}").id
            return abs(data.xaxis[knee] @ np.cross(feet[side] - data.xanchor[knee], weight))
    return 0.0


def visual_meshes(server, model: mujoco.MjModel) -> list:
    meshes = []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_contype[g]:  # the other copy collides
            continue
        m, material = model.geom_dataid[g], model.geom_matid[g]
        vertex, face = model.mesh_vertadr[m], model.mesh_faceadr[m]
        colour = model.mat_rgba[material] if material >= 0 else model.geom_rgba[g]
        handle = server.scene.add_mesh_simple(
            f"/robot/{g}",
            model.mesh_vert[vertex : vertex + model.mesh_vertnum[m]],
            model.mesh_face[face : face + model.mesh_facenum[m]],
            color=tuple(int(255 * c) for c in colour[:3]),
        )
        meshes.append((g, handle))
    return meshes


def view(walk: Walk, model: mujoco.MjModel):
    import viser

    data = mujoco.MjData(model)
    server = viser.ViserServer(port=walk.a.port, verbose=False)
    server.scene.set_up_direction("+z")
    grid = server.scene.add_grid("/floor", width=4, height=4, cell_size=0.1, section_size=0.5)
    meshes = visual_meshes(server, model)

    @server.on_client_connect
    def _(client):
        client.camera.position, client.camera.look_at = (0.7, -0.6, 0.4), (0.0, 0.0, 0.15)

    gui = server.gui
    with gui.add_folder("Walk"):
        command = [
            gui.add_slider(label, -limit, limit, step, 0.0)
            for label, limit, step in (
                ("Forward [m/s]", 0.2, 0.01),
                ("Sideways, left [m/s]", 0.12, 0.01),
                ("Turn, left [rad/s]", 0.8, 0.05),
            )
        ]
        stop = gui.add_button("Stop (march on the spot)")
        speed = gui.add_slider("Playback speed", 0.1, 1.0, 0.05, walk.a.speed)
        pause = gui.add_checkbox("Pause", False)
    with gui.add_folder("Gait (restarts the walk)"):
        gait = {name: gui.add_slider(*slider, getattr(walk.a, name)) for name, slider in GAIT.items()}
        defaults = gui.add_button("Back to the starting settings")
    readout = gui.add_markdown("")

    start = {name: getattr(walk.a, name) for name in GAIT}

    @stop.on_click
    def _(event):
        for slider in command:
            slider.value = 0.0

    @defaults.on_click
    def _(event):
        for name, slider in gait.items():
            slider.value = start[name]

    print(f"Open http://localhost:{server.get_port()}  (Ctrl+C here to quit)")
    built = tried = wanted = {name: round(value, 3) for name, value in start.items()}
    recent = collections.deque(maxlen=100)  # the last 2 s of walking
    changed_at, problem, frame = 0.0, "", 0
    next_frame = time.monotonic()
    while True:
        # a number typed next to a slider can be outside its range
        values = {name: round(float(np.clip(gait[name].value, *GAIT[name][1:3])), 3) for name in GAIT}
        if values != wanted:
            wanted, changed_at = values, time.monotonic()
        if wanted != tried and time.monotonic() - changed_at > 0.4:  # the slider has come to rest
            tried = wanted
            vars(walk.a).update(wanted)
            try:
                walk.reset()
                built, problem = wanted, ""
            except RuntimeError as error:  # no walk exists with some combinations
                problem = f"**These settings don't work, keeping the previous ones:** {error}"
                vars(walk.a).update(built)
                walk.reset()
            recent.clear()
        if not pause.value:
            try:
                walk.set_command(np.array([np.clip(slider.value, slider.min, slider.max) for slider in command]))
                walk.tick()
            except RuntimeError as error:
                problem = f"**The walk broke down and was restarted:** {error}"
                for slider in command:
                    slider.value = 0.0
                walk.reset()
            walk.pose(model, data)
            base = walk.robot.get_T_world_fbase()
            middle = (walk.robot.get_T_world_left()[:2, 3] + walk.robot.get_T_world_right()[:2, 3]) / 2
            recent.append(
                (
                    np.array([walk.robot.get_joint(name) for name in LEGS]),
                    float(base[:2, 1] @ (base[:2, 3] - middle)),  # how far the body is off to the side
                    knee_load(walk, model, data),
                )
            )

        # the robot stays in the middle and the floor moves under it
        offset = np.array([data.qpos[0], data.qpos[1], 0.0])
        with server.atomic():
            grid.position = (-(offset[0] % 0.5), -(offset[1] % 0.5), 0.0)
            for g, handle in meshes:
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, data.geom_xmat[g])
                handle.position, handle.wxyz = data.geom_xpos[g] - offset, quat

        frame += 1
        if frame % 10 == 0 and len(recent) > 1:
            joints, sideways, load = (np.array(v) for v in zip(*recent, strict=True))
            options = " ".join(f"--{name.replace('_', '-')} {value:g}" for name, value in built.items())
            readout.content = (
                f"{problem}\n\n**Last 2 s**\n\n"
                f"- fastest joint: **{np.abs(np.diff(joints, axis=0)).max() / DT:.1f} rad/s** (servo: 9 unloaded)\n"
                f"- rocking: **{np.ptp(sideways) * 100:.1f} cm**\n"
                f"- knee, standing on one leg: **{load.max():.2f} N·m** (servo stalls at 1.4)\n\n"
                f"Start with these settings again:\n\n```\n{options}\n```"
            )
        next_frame = max(next_frame + DT / float(np.clip(speed.value, 0.1, 1.0)), time.monotonic() - 0.1)
        time.sleep(max(0.0, next_frame - time.monotonic()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step-time", type=float, default=0.25, help="how long a foot is in the air [s]")
    ap.add_argument("--double-support", type=float, default=0.2, help="time on both feet, as a share of --step-time")
    ap.add_argument("--lift", type=float, default=0.03, help="how high a foot is lifted [m]")
    ap.add_argument("--height", type=float, default=0.24, help="centre of mass above the floor [m]; 0.253 at zero pose")
    ap.add_argument("--width", type=float, default=0.18, help="between the feet [m]; 0.204 at zero pose")
    ap.add_argument("--lean", type=float, default=0.0, help="trunk pitched forward [degrees]")
    ap.add_argument("--test", action="store_true", help="no viewer: walk every command and print what happened")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed; 0.25 is slow motion")
    ap.add_argument("--port", type=int, default=8090, help="port of the web page")
    ap.add_argument("--save", action="store_true", help=f"write the walks that training copies to {TABLE}")
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(os.path.join(REPO, "trotter_description", "scene.xml"))
    walk = Walk(model, a)
    if a.save:
        save(walk, os.path.join(REPO, TABLE))
        return
    if a.test:
        check(walk, model)
        return
    try:
        view(walk, model)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
