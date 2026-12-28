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
    """

    cfg: MixedVelocityCommandCfg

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

    single_min: float = 0.4
    """Smallest speed of a single-direction command, as a share of the largest."""
