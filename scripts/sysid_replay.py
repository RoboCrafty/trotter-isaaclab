# SPDX-License-Identifier: BSD-3-Clause

"""Replay a real-robot servo log (commanded joint angles) in the simulation and record the simulated response.

The robot's base is held in the air (pose rewritten every step, velocity zeroed), so the joints move without load
from the ground, like a robot hung on a stand. The commands from the CSV (degrees, columns ``cmd_<joint>``) are fed
to the same position actuators the policy uses, at the log's 100 Hz. The result is saved to an .npz that
``scripts/sysid_compare.py`` plots against the real measurements.

    isaaclab -p scripts/sysid_replay.py --task Trotter-Velocity-Flat-v0 --num_envs 1 \
        --log /path/to/sine_2026-11-28_22-52-47.csv --out /path/to/sim_sine.npz
"""

import argparse
import contextlib
import math
import sys

import numpy as np
import torch
import warp as wp

import isaaclab_tasks  # noqa: F401
import trotter_isaaclab.tasks  # noqa: F401
from isaaclab_rl.entrypoints.backends import play_rsl_rl as P

JOINTS = ["thigh_left", "hip_left", "knee_left", "thigh_right", "hip_right", "knee_right"]
CONTROL_DT = 0.01  # the log's command rate
PIN_HEIGHT = 0.6  # [m] base height while hung


def _to_torch(x):
    return x if isinstance(x, torch.Tensor) else wp.to_torch(x)


def _load_commands(path):
    """Read the log; return commands [rad] on a uniform 100 Hz grid (zero-order hold) and the grid times."""
    import csv

    with open(path) as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_cmd"]) for r in rows])
    cmd = np.array([[float(r[f"cmd_{j}"]) for j in JOINTS] for r in rows])
    grid = np.arange(0.0, t[-1], CONTROL_DT)
    idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
    return grid, np.deg2rad(cmd[idx])


def main():
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--log", required=True)
    own.add_argument("--out", required=True)
    own_args, rest = own.parse_known_args(sys.argv[1:])
    args_cli = P._parse_args(rest)

    grid, cmd = _load_commands(own_args.log)

    env_cfg, agent_cfg = P.resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    env_cfg.scene.num_envs = 1
    # 100 Hz control like the log: sim dt is 0.005 s, so decimation 2
    env_cfg.decimation = int(round(CONTROL_DT / env_cfg.sim.dt))
    env_cfg.episode_length_s = 1.0e6
    # no pushes, no random resets, no terminations: we only want the actuator response
    for group in (env_cfg.terminations, env_cfg.events):
        for name in list(vars(group)):
            if not name.startswith("_") and getattr(group, name) is not None:
                setattr(group, name, None)

    with P.launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = P.create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: P.close_env(env))
        task = env.unwrapped
        robot = task.scene["robot"]
        imu = task.scene["imu"]
        device = task.device

        # actions are scaled offsets from the default pose (all zeros); map our joint order to the robot's
        names = list(robot.joint_names)
        order = [names.index(f"joint_{j}") for j in JOINTS]
        scale = float(task.action_manager.get_term("joint_pos")._scale) if hasattr(
            task.action_manager.get_term("joint_pos"), "_scale"
        ) else 0.25
        print(f"[sysid] joints {names}, action scale {scale}, control dt {task.step_dt}")
        assert abs(task.step_dt - CONTROL_DT) < 1e-6, task.step_dt

        env.reset()
        pose = torch.tensor([[0.0, 0.0, PIN_HEIGHT, 0.0, 0.0, 0.0, 1.0]], device=device)  # x y z qx qy qz qw
        zero_vel = torch.zeros((1, 6), device=device)

        rec = {k: [] for k in ("q", "qd", "torque", "gyro", "acc")}
        for k in range(len(grid)):
            robot.write_root_pose_to_sim_index(root_pose=pose)
            robot.write_root_velocity_to_sim_index(root_velocity=zero_vel)
            action = torch.zeros((1, len(names)), device=device)
            action[0, order] = torch.tensor(cmd[k], dtype=torch.float32, device=device) / scale
            task.step(action)
            rec["q"].append(_to_torch(robot.data.joint_pos)[0][order].cpu().numpy())
            rec["qd"].append(_to_torch(robot.data.joint_vel)[0][order].cpu().numpy())
            rec["torque"].append(_to_torch(robot.data.applied_torque)[0][order].cpu().numpy())
            rec["gyro"].append(_to_torch(imu.data.ang_vel_b)[0].cpu().numpy())
            rec["acc"].append(_to_torch(imu.data.lin_acc_b)[0].cpu().numpy())

        np.savez(own_args.out, t=grid, cmd=cmd, **{k: np.array(v) for k, v in rec.items()}, joints=np.array(JOINTS))
        print(f"[sysid] saved {own_args.out}: {len(grid)} steps, {grid[-1]:.1f} s")


if __name__ == "__main__":
    main()
