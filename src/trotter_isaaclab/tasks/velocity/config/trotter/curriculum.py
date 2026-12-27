# SPDX-License-Identifier: BSD-3-Clause

"""Make the robot's life harder only once it can walk."""

from __future__ import annotations

from collections.abc import Sequence

from isaaclab.envs import ManagerBasedRLEnv


def harden(env: ManagerBasedRLEnv, env_ids: Sequence[int], ramp: tuple[int, int], easy: dict, full: dict) -> float:
    """Take sensor faults, pushes, joint zero errors and the smoothness penalty from ``easy`` to ``full``.

    Linearly over ``ramp``, in environment steps. Both dicts have the same keys (see ``HARDEN_EASY`` in the
    environment). Returns how far along it is (0 to 1), which is logged.
    """
    done = min(max((env.common_step_counter - ramp[0]) / (ramp[1] - ramp[0]), 0.0), 1.0)
    now = {key: easy[key] + done * (full[key] - easy[key]) for key in easy}

    observations = env.observation_manager
    terms = dict(zip(observations.active_terms["policy"], observations._group_obs_term_cfgs["policy"], strict=True))
    for name, key in (("imu_ang_vel", "gyro_noise"), ("imu_lin_acc", "accel_noise")):
        terms[name].noise.n_min, terms[name].noise.n_max = -now[key], now[key]
    terms["imu_ang_vel"].params["gain_range"] = (now["gyro_gain_low"], now["gyro_gain_high"])

    env.action_manager.get_term("joint_pos").cfg.max_joint_offset = now["joint_offset"]
    env.reward_manager.get_term_cfg("action_rate_l2").weight = now["action_rate"]

    push = env.event_manager.get_term_cfg("push_robot")
    push.interval_range_s = (now["push_interval_low"], now["push_interval_high"])
    push.params["velocity_range"] = {
        axis: (-now[f"push_{axis}"], now[f"push_{axis}"]) for axis in ("x", "y", "roll", "pitch", "yaw")
    }
    return done
