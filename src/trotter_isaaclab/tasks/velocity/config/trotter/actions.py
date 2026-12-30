# SPDX-License-Identifier: BSD-3-Clause

"""Joint position action with a command delay, like the real robot's sensing and communication lag."""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass
from isaaclab.utils.buffers import DelayBuffer


class DelayedJointPositionAction(JointPositionAction):
    """Sends each target to the servos a random number of policy steps late, fixed for an episode.

    Also models each servo's zero error: the joint goes ``joint_offset`` past its target, and reports the angle
    without it (``observations.joint_pos_offset``). And the play in its gears: the target the joint follows only
    moves once the one sent is more than half the play away from it, so small back-and-forth commands do nothing.
    """

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._delay = DelayBuffer(cfg.buffer_length, self.num_envs, device=self.device)
        self.joint_offset = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        # joint positions before this step's physics, to measure the speed the way the Raspberry Pi does
        self.previous_joint_pos = self._asset.data.joint_pos.torch.clone()
        self._half_play = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._followed = torch.zeros(self.num_envs, self.action_dim, device=self.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[slice(None) if env_ids is None else env_ids]
        # max_delay is read here so that a curriculum can raise it during training
        lags = torch.randint(0, round(self.cfg.max_delay) + 1, (len(ids),), dtype=torch.int, device=self.device)
        self.set_delay(lags, ids)
        self._delay.reset(ids)
        self.joint_offset[ids] = self.cfg.max_joint_offset * (2 * torch.rand_like(self.joint_offset[ids]) - 1)
        self.previous_joint_pos[ids] = self._asset.data.joint_pos.torch[ids]
        self._half_play[ids] = 0.5 * self.cfg.max_joint_play * torch.rand_like(self._half_play[ids])
        self._followed[ids] = self._asset.data.default_joint_pos.torch[ids]

    def set_delay(self, steps: torch.Tensor, env_ids: torch.Tensor):
        """Give these robots a fixed delay [policy steps] until their next reset."""
        self._delay.set_time_lag(steps, env_ids)

    def process_actions(self, actions: torch.Tensor):
        # Delayed here, once per policy step: with Newton, apply_actions is not called every physics step.
        self.previous_joint_pos[:] = self._asset.data.joint_pos.torch
        super().process_actions(actions)
        sent = self._delay.compute(self._processed_actions)
        self._followed[:] = torch.clamp(self._followed, sent - self._half_play, sent + self._half_play)
        self._processed_actions[:] = self._followed + self.joint_offset


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction

    max_delay: float = 0
    """Largest delay [policy steps]; each episode draws one from 0 to this."""

    buffer_length: int = 8
    """Largest value ``max_delay`` can take."""

    max_joint_offset: float = 0.0
    """Largest zero error of a joint [rad], either way; drawn for each joint at each reset."""

    max_joint_play: float = 0.0
    """Largest play in a joint's gears [rad], end to end; drawn for each joint at each reset."""
