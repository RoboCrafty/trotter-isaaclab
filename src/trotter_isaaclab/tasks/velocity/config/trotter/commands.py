# SPDX-License-Identifier: BSD-3-Clause

"""Velocity commands that also ask for one thing at a time."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class MixedVelocityCommand(UniformVelocityCommand):
    """A share of the commands is only forward/back, only sideways or only turning.

    With all three drawn independently, "turn on the spot" or "step to the side" almost never come up, and are
    forgotten. These commands are at least ``single_min`` of the largest speed, so that they ask for a real move.

    It also logs ``follow_score``, from 0 to 1: how much of what was asked the robot did, averaged over a whole
    attempt. Moving exactly as asked is 1; standing still when asked to move is 0, however slow the command; half
    the speed, or half as much again, is 0.5. The time after a fall counts as 0. (Isaac Lab's ``success_rate``
    only checks fixed error limits, which standing still often passes.)
    """

    cfg: MixedVelocityCommandCfg

    def __init__(self, cfg: MixedVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.metrics["follow_score"] = torch.zeros(self.num_envs, device=self.device)
        self._score_sum = torch.zeros(self.num_envs, device=self.device)
        self._smooth_vel = torch.zeros(self.num_envs, 3, device=self.device)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        """Where in the gait cycle each robot is, 0 to 1; stays 0 while told to stand (see ``gait_cycle``)."""

    @property
    def moving(self) -> torch.Tensor:
        """True where the robot is told to move or to turn."""
        return torch.linalg.norm(self.vel_command_b, dim=1) > self.cfg.moving_threshold

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = slice(None) if env_ids is None else env_ids
        self.metrics["follow_score"][ids] = self._score_sum[ids] / self._env.max_episode_length
        extras = super().reset(env_ids)
        self._score_sum[ids] = 0.0
        self._smooth_vel[ids] = 0.0
        self.phase[ids] = 0.0
        return extras

    def _update_command(self):
        super()._update_command()
        if self.cfg.gait_cycle:
            self.phase = torch.where(self.moving, (self.phase + self._env.step_dt / self.cfg.gait_cycle) % 1.0, 0.0)

    def _update_metrics(self):
        super()._update_metrics()
        velocity = torch.cat(
            [self.robot.data.root_lin_vel_b.torch[:, :2], self.robot.data.root_ang_vel_b.torch[:, 2:3]], 1
        )
        # averaged over about a second, so that the wobble of each step does not count as a miss
        self._smooth_vel += (velocity - self._smooth_vel) * (self._env.step_dt / self.cfg.score_smoothing)
        speed, turn = self.cfg.score_scale
        miss = self.vel_command_b - self._smooth_vel
        miss = torch.linalg.norm(miss[:, :2], dim=1) / speed + miss[:, 2].abs() / turn
        asked = torch.linalg.norm(self.vel_command_b[:, :2], dim=1) / speed + self.vel_command_b[:, 2].abs() / turn
        self._score_sum += (1.0 - miss / asked.clamp(min=self.cfg.score_floor)).clamp(0.0, 1.0)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = ids[torch.rand(len(ids), device=self.device) < self.cfg.rel_single_envs]
        axis = torch.randint(0, 3, (len(ids),), device=self.device)
        r = self.cfg.ranges
        ranges = torch.tensor([r.lin_vel_x, r.lin_vel_y, r.ang_vel_z], device=self.device)[axis]
        size = torch.empty(len(ids), device=self.device).uniform_(self.cfg.single_min, 1.0)
        backwards = torch.rand(len(ids), device=self.device) < 0.5
        self.vel_command_b[ids] = 0.0
        self.vel_command_b[ids, axis] = size * torch.where(backwards, ranges[:, 0], ranges[:, 1])


@configclass
class MixedVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = MixedVelocityCommand

    rel_single_envs: float = 0.0
    """Share of the commands with only one direction; the rest mix all three."""

    gait_cycle: float = 0.0
    """Length of one gait cycle [s] for ``phase``; 0 for a task without a gait clock."""

    moving_threshold: float = 0.1
    """Commands no larger than this (length of forward, left, turn) mean stand still."""

    single_min: float = 0.4
    """Smallest speed of a single-direction command, as a share of the largest."""

    score_scale: tuple[float, float] = (0.4, 1.0)
    """Largest speed [m/s] and turn rate [rad/s]: ``follow_score`` weighs misses in each relative to these."""

    score_floor: float = 0.25
    """Smallest command the miss is compared with (0.25 is 0.1 m/s), so that standing commands can be scored."""

    score_smoothing: float = 1.0
    """Time over which the velocity is averaged before it is scored [s]."""
