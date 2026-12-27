# SPDX-License-Identifier: BSD-3-Clause

"""Measure how a trained Trotter policy walks and draw its legs.

The robot is driven with six fixed commands on flat ground. A short table is printed and a picture is saved:
side views walking forward and backward, and a view from behind stepping left. Run it on the GPU machine:

    isaaclab -p scripts/gait_report.py --checkpoint /path/to/model_20000.pt

The picture is saved next to the checkpoint as ``gait_<name>.png`` (change with ``--output``). A checkpoint
trained with older code (different observations) needs that code first on ``PYTHONPATH``.

With ``--delay_test`` it instead checks how late commands may arrive before the robot gets unsteady, standing and
walking, with the training's sensor noise. With ``--shake_test`` it checks that shaky sensor readings, or being
held off the ground, do not set the robot flailing.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from isaaclab_rl.entrypoints.backends import play_rsl_rl as P

# Register the tasks: Isaac Lab's own tasks and this project's (the `isaaclab` command does this for you).
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.core.velocity import mdp

import trotter_isaaclab.tasks  # noqa: F401
from trotter_isaaclab.assets.trotter import FOOT_SOLE_POINTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COMMANDS = {  # forward [m/s], left [m/s], turn left [rad/s]
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.2, 0.0, 0.0),
    "back": (-0.2, 0.0, 0.0),
    "left": (0.0, 0.15, 0.0),
    "right": (0.0, -0.15, 0.0),
    "turn left": (0.0, 0.0, 0.6),
    "turn right": (0.0, 0.0, -0.6),
}
ENVS_PER_COMMAND = 8
STEPS, SETTLE_STEPS = 400, 100
# (right, left). The bodies are named after the opposite side of the joints they carry.
FEET = ("lower_leg_link_2", "lower_leg_link")
LEGS = (("hip_left", "ac1_2", "lower_leg_link_2"), ("hip_right", "ac2", "lower_leg_link"))
DELAY_STEPS = (0, 1, 2, 3, 4)  # command delays for --delay_test [policy steps of 20 ms]
SHAKE_CASES = ("walking 0.2", "standing", "accel jolts +-10", "gyro shake +-1", "held in the air")


def shake_test(env, policy) -> None:
    """Sensor readings shaken harder than in training, and the robot held off the ground."""
    task = env.unwrapped
    robot = task.scene["robot"]
    command = task.command_manager.get_term("base_velocity")
    om = task.observation_manager
    sizes = [d[0] for d in om.group_obs_term_dim["policy"]]
    start = {name: sum(sizes[:i]) for i, name in enumerate(om.active_terms["policy"])}
    size = dict(zip(om.active_terms["policy"], sizes, strict=True))
    ids = torch.arange(task.num_envs, device=task.device)
    case = ids // 8
    want = torch.zeros(task.num_envs, 3, device=task.device)
    want[case == 0, 0] = 0.2
    held = ids[case == 4]
    hold = robot.data.root_link_pose_w.torch[held].clone()
    hold[:, 2] += 0.15
    # extra noise on the sensor readings, carried along in their history
    shaken = {"imu_lin_acc": (2, 10.0), "imu_ang_vel": (3, 1.0)}
    noise = {n: torch.zeros(task.num_envs, size[n], device=task.device) for n in shaken}
    obs = env.get_observations()
    falls = torch.zeros(task.num_envs, device=task.device)
    log = []
    for step in range(STEPS):
        with torch.inference_mode():
            command.vel_command_b[:] = want
            x = obs["policy"].clone()
            for name, (which, amount) in shaken.items():
                new = (torch.rand(task.num_envs, 3, device=task.device) * 2 - 1) * amount * (case == which)[:, None]
                noise[name] = torch.cat([noise[name][:, 3:], new], 1)
                x[:, start[name] : start[name] + size[name]] += noise[name]
            shaken_obs = obs.clone()
            shaken_obs["policy"] = x
            robot.write_root_pose_to_sim_index(root_pose=hold, env_ids=held)
            robot.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(len(held), 6, device=task.device), env_ids=held
            )
            obs, _, dones, _ = env.step(policy(shaken_obs))
            policy.reset(dones)
        if step >= SETTLE_STEPS:
            falls += task.termination_manager.get_term("base_contact").float()
            log.append(
                torch.stack(
                    [robot.data.joint_vel.torch.abs().mean(1), robot.data.root_lin_vel_b.torch[:, 0]], 1
                ).clone()
            )
    motion = torch.stack(log).mean(0)
    per_minute = falls / ((STEPS - SETTLE_STEPS) * task.step_dt) * 60
    print("case              joint speed[rad/s]  forward[m/s]  falls/min")
    for i, name in enumerate(SHAKE_CASES):
        m = motion[case == i].mean(0)
        print(f"{name:17s} {m[0]:18.1f}  {m[1]:12.2f}  {per_minute[case == i].mean():9.1f}")


def delay_test(env, policy) -> None:
    """For each delay, eight robots stand and eight walk forward, after a small push."""
    task = env.unwrapped
    robot = task.scene["robot"]
    command = task.command_manager.get_term("base_velocity")
    action = task.action_manager.get_term("joint_pos")
    envs = torch.arange(task.num_envs, device=task.device)
    delays = torch.tensor(DELAY_STEPS, device=task.device, dtype=torch.int).repeat_interleave(16)
    walking = envs % 16 >= 8
    want = torch.zeros(task.num_envs, 3, device=task.device)
    want[walking, 0] = 0.2
    mdp.push_by_setting_velocity(task, envs, velocity_range={"x": (0.08, 0.08), "roll": (0.3, 0.3)})
    obs = env.get_observations()
    falls, turn, speed = torch.zeros(task.num_envs, device=task.device), [], []
    for step in range(STEPS):
        with torch.inference_mode():
            action.set_delay(delays, envs)  # a reset would draw a new one
            command.vel_command_b[:] = want
            obs, _, dones, _ = env.step(policy(obs))
            policy.reset(dones)
        if step >= SETTLE_STEPS:
            falls += task.termination_manager.get_term("base_contact").float()
            turn.append(robot.data.root_ang_vel_b.torch.norm(dim=1).clone())
            speed.append(robot.data.root_lin_vel_b.torch[:, 0].clone())
    per_minute = falls / ((STEPS - SETTLE_STEPS) * task.step_dt) * 60
    turn, speed = torch.stack(turn).mean(0), torch.stack(speed).mean(0)
    print("delay   standing: wobble[rad/s]  falls/min   walking 0.2 m/s: speed  falls/min")
    for i, steps in enumerate(DELAY_STEPS):
        stand, walk = (envs // 16 == i) & ~walking, (envs // 16 == i) & walking
        steady = per_minute[stand | walk].mean() < 1.0 and turn[stand].mean() < 1.0
        print(
            f"{steps * task.step_dt * 1000:3.0f} ms  {turn[stand].mean():23.2f}  {per_minute[stand].mean():9.1f}"
            f"  {speed[walk].mean():22.2f}  {per_minute[walk].mean():9.1f}   {'steady' if steady else 'UNSTEADY'}"
        )


def record(env, policy) -> dict[str, torch.Tensor]:
    """Drive the commands and return the motion, shaped (steps, envs, ...). Positions are relative to the base."""
    task = env.unwrapped
    robot, sensor = task.scene["robot"], task.scene.sensors["contact_forces"]
    command = task.command_manager.get_term("base_velocity")
    want = torch.tensor(list(COMMANDS.values()), device=task.device).repeat_interleave(ENVS_PER_COMMAND, 0)
    sole = torch.tensor([FOOT_SOLE_POINTS[f] for f in FEET], device=task.device)
    feet_ids = [sensor.body_names.index(f) for f in FEET]
    log = {k: [] for k in ("sole", "leg", "contact", "velocity", "joints", "torso")}
    obs = env.get_observations()
    for step in range(STEPS):
        with torch.inference_mode():
            command.vel_command_b[:] = want
            obs, _, dones, _ = env.step(policy(obs))
            policy.reset(dones)
        if step < SETTLE_STEPS:
            continue
        pos, quat = robot.data.body_link_pos_w.torch, robot.data.body_link_quat_w.torch
        base, heading = robot.data.root_pos_w.torch, yaw_quat(robot.data.root_quat_w.torch)

        def local(points, base=base, heading=heading):
            shape = (len(want),) + (1,) * (points.dim() - 2)
            return quat_apply_inverse(
                heading.view(*shape, 4).expand(*points.shape[:-1], 4), points - base.view(*shape, 3)
            )

        soles = []
        for i, foot in enumerate(FEET):
            body = robot.body_names.index(foot)
            turned = quat_apply(quat[:, body, None].expand(-1, 4, -1), sole[i].expand(len(want), -1, -1))
            soles.append(local(pos[:, body, None] + turned))
        log["sole"].append(torch.stack(soles, 1))
        legs = [local(pos[:, [robot.body_names.index(b) for b in leg]]) for leg in LEGS]
        log["leg"].append(torch.stack(legs, 1))
        log["contact"].append(sensor.data.current_contact_time.torch[:, feet_ids] > 0)
        log["velocity"].append(
            torch.cat([robot.data.root_lin_vel_b.torch[:, :2], robot.data.root_ang_vel_b.torch[:, 2:3]], 1)
        )
        log["joints"].append(robot.data.joint_pos.torch.clone())
        up = torch.tensor((0.0, 0.0, 0.1), device=task.device).expand(len(want), -1)
        log["torso"].append(local(base + quat_apply(robot.data.root_quat_w.torch, up)))
    return {k: torch.stack(v).cpu() for k, v in log.items()}


def report(motion: dict[str, torch.Tensor], joint_names: list[str], dt: float) -> None:
    contact = motion["contact"]
    height = motion["sole"][..., 2].amin(3)
    spacing = motion["sole"].mean(3)[:, :, 1, 1] - motion["sole"].mean(3)[:, :, 0, 1]
    # angle of each sole from level, from two of its edges
    sole = motion["sole"]
    normal = torch.linalg.cross(sole[..., 2, :] - sole[..., 0, :], sole[..., 1, :] - sole[..., 0, :])
    tilt = 57.3 * torch.acos((normal[..., 2].abs() / normal.norm(dim=-1)).clamp(max=1.0))
    print(
        "command     asked   got  steps/s/foot  swing[s]  lift[mm]  crossed  thigh/knee bend[deg]  foot tilt on ground"
        "  feet apart[mm]"
    )
    for i, (name, command) in enumerate(COMMANDS.items()):
        envs = range(ENVS_PER_COMMAND * i, ENVS_PER_COMMAND * (i + 1))
        axis = 0 if command[0] else 1 if command[1] else 2
        swings, lifts = [], []
        for e in envs:
            for f in range(2):
                start = None
                for k in range(1, len(contact)):
                    if contact[k - 1, e, f] and not contact[k, e, f]:
                        start = k
                    elif contact[k, e, f] and not contact[k - 1, e, f] and start is not None:
                        swings.append((k - start) * dt)
                        lifts.append((height[start:k, e, f] - height[start:k, e, 1 - f]).max().item())
        rate = len(swings) / (len(envs) * 2 * len(contact) * dt)
        swing, lift = (torch.tensor(x or [0.0]).median().item() for x in (swings, lifts))
        bend = [
            motion["joints"][:, list(envs)][..., [n.startswith(f"joint_{j}") for n in joint_names]].abs()
            for j in ("thigh", "knee")
        ]
        thigh, knee = (57.3 * b.flatten().quantile(0.95).item() for b in bend)
        print(
            f"{name:11s} {command[axis]:+.2f} {motion['velocity'][:, list(envs), axis].mean():+.2f}"
            f"  {rate:12.1f}  {swing:8.2f}  {1000 * lift:8.0f}  {(spacing[:, list(envs)] < 0).float().mean():6.0%}"
            f"  {thigh:9.0f} / {knee:<8.0f}  {tilt[:, list(envs)][contact[:, list(envs)]].mean():9.0f}"
            f"  {1000 * spacing[:, list(envs)].quantile(0.1):18.0f}"
        )


def draw(motion: dict[str, torch.Tensor], path: Path, title: str, dt: float) -> None:
    """One row per command: four moments seen from the side, then the same four seen from behind."""
    foot = motion["sole"].mean(3)
    rows = ("stand", "forward", "back", "left", "turn right")
    fig, axes = plt.subplots(len(rows), 8, figsize=(20, 3 * len(rows)), sharex=True, sharey=True)
    for row, name in enumerate(rows):
        env = ENVS_PER_COMMAND * list(COMMANDS).index(name)
        for column, ax in enumerate(axes[row]):
            k = 100 + 5 * (column % 4)
            behind = column >= 4
            axis = 1 if behind else 0
            # seen from behind, the robot's left (positive y) belongs on the left of the picture
            sign = -1.0 if behind else 1.0
            torso = motion["torso"][k, env]
            ax.plot([0.0, sign * torso[axis]], [0.0, torso[2]], color="black", lw=3)
            for f, colour in ((0, "tab:red"), (1, "tab:blue")):
                leg = torch.cat([motion["leg"][k, env, f], foot[k, env, f : f + 1]])
                ax.plot(sign * leg[:, axis], leg[:, 2], "-o", color=colour, ms=3)
                sole = motion["sole"][k, env, f]
                ends = sole[sole[:, axis].argsort()][[0, -1]]
                ax.plot(sign * ends[:, axis], ends[:, 2], color=colour, lw=4)
            ax.set_aspect("equal")
            view = "from behind" if behind else "side, front is right"
            ax.set_title(f"{name}: {view}  t={5 * (column % 4) * dt:.1f}s", fontsize=9)
    fig.suptitle(f"{title}   red = right leg, blue = left leg, black = body's upright axis")
    fig.tight_layout()
    fig.savefig(path, dpi=75)


def main() -> None:
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--output", type=Path, default=None)
    own.add_argument("--delay_test", action="store_true")
    own.add_argument("--shake_test", action="store_true")
    own_args, rest = own.parse_known_args(sys.argv[1:])
    if "--task" not in rest:
        rest += ["--task", "Trotter-Velocity-Flat-v0"]
    args = P._parse_args(rest)
    if args.checkpoint is None:
        raise SystemExit("Pass --checkpoint /path/to/model_N.pt")
    checkpoint = Path(args.checkpoint).resolve()

    env_cfg, agent_cfg = P.resolve_task_config(args.task, args.agent, play_mode=True)
    command = env_cfg.commands.base_velocity
    command.resampling_time_range, command.rel_standing_envs = (1.0e9, 1.0e9), 0.0
    with P.launch_simulation(env_cfg, args):
        agent_cfg = P.cli_args.update_rsl_rl_cfg(agent_cfg, args)
        P.apply_env_overrides(args, env_cfg)
        env_cfg.scene.num_envs = ENVS_PER_COMMAND * len(COMMANDS)
        if own_args.delay_test:
            env_cfg.scene.num_envs = 16 * len(DELAY_STEPS)
            env_cfg.observations.policy.enable_corruption = True
        if own_args.shake_test:
            env_cfg.scene.num_envs = 8 * len(SHAKE_CASES)
            env_cfg.observations.policy.enable_corruption = True
        env_cfg.seed = agent_cfg.seed
        P.configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
        env = P.create_isaaclab_env(args.task, env_cfg, args, convert_marl_to_single_agent=False)
        env = P.wrap_rsl_rl_env(env, agent_cfg)
        runner = P.create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(str(checkpoint), map_location=agent_cfg.device)
        task = env.unwrapped
        policy = runner.get_inference_policy(device=task.device)
        if own_args.delay_test:
            delay_test(env, policy)
        elif own_args.shake_test:
            shake_test(env, policy)
        else:
            motion = record(env, policy)
            report(motion, task.scene["robot"].joint_names, task.step_dt)
            output = own_args.output or checkpoint.with_name(f"gait_{checkpoint.stem}.png")
            draw(motion, output, f"{checkpoint.parent.name}/{checkpoint.name}", task.step_dt)
            print(f"picture: {output}")
        env.close()


if __name__ == "__main__":
    main()
