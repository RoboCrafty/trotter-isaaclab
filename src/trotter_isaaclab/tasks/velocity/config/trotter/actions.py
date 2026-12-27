# SPDX-License-Identifier: BSD-3-Clause

"""Joint position action with a command delay, like the real robot's sensing and communication lag."""

from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass
from isaaclab.utils.buffers import DelayBuffer


class DelayedJointPositionAction(JointPositionAction):
    """Sends each target to the servos a random number of physics steps late, fixed for an episode."""

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._delay = DelayBuffer(cfg.buffer_length, self.num_envs, device=self.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[slice(None) if env_ids is None else env_ids]
        # max_delay is read here so that a curriculum can raise it during training
        lags = torch.randint(0, round(self.cfg.max_delay) + 1, (len(ids),), dtype=torch.int, device=self.device)
        self.set_delay(lags, ids)
        self._delay.reset(ids)

    def set_delay(self, steps: torch.Tensor, env_ids: torch.Tensor):
        """Give these robots a fixed delay [physics steps] until their next reset."""
        self._delay.set_time_lag(steps, env_ids)

    def apply_actions(self):  # called every physics step
        target = self._delay.compute(self.processed_actions)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = DelayedJointPositionAction

    max_delay: float = 0
    """Largest delay [physics steps]; each episode draws one from 0 to this."""

    buffer_length: int = 8
    """Largest value ``max_delay`` can take."""
