# SPDX-License-Identifier: BSD-3-Clause

"""Make the robot's life harder only once it can walk, and only as fast as it copes."""

from __future__ import annotations

from collections.abc import Sequence

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

HARDER_ABOVE, EASIER_BELOW = 0.7, 0.5
"""How long the robots stay up, as a share of a whole episode, above which things get harder, and below which
they get easier again. In between they stay as they are."""


class harden(ManagerTermBase):
    """Take sensor faults, pushes, joint zero errors and the smoothness penalty from ``easy`` to ``full``.

    Nothing changes before environment step ``start``. After it, the level only rises while the robots stay up,
    taking at least ``duration`` steps from 0 to 1. Both dicts have the same keys (see ``HARDEN_EASY`` in the
    environment). Returns the level, which is logged.
    """

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.level, self.stays_up, self._step = 0.0, 0.0, 0

    def __call__(
        self, env: ManagerBasedRLEnv, env_ids: Sequence[int], start: int, duration: int, easy: dict, full: dict
    ) -> float:
        # running average of how long the episodes that just ended lasted
        lengths = env.episode_length_buf[env_ids].float()
        if len(lengths):
            share = len(lengths) / env.num_envs
            self.stays_up += share * (float(lengths.mean()) / env.max_episode_length - self.stays_up)

        elapsed, self._step = env.common_step_counter - self._step, env.common_step_counter
        if env.common_step_counter >= start:
            direction = 1 if self.stays_up > HARDER_ABOVE else -1 if self.stays_up < EASIER_BELOW else 0
            self.level = min(max(self.level + direction * elapsed / duration, 0.0), 1.0)
        self._apply(env, {key: easy[key] + self.level * (full[key] - easy[key]) for key in easy})
        return self.level

    def _apply(self, env: ManagerBasedRLEnv, now: dict):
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
