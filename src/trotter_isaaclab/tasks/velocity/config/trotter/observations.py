# SPDX-License-Identifier: BSD-3-Clause

"""What the policy senses, imperfect in the ways the real robot's readings are."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, ObservationTermCfg

from isaaclab_tasks.core.velocity import mdp


class imu_ang_vel_gain(ManagerTermBase):
    """The gyro times a gain per axis, drawn for each robot at each reset.

    The real body and IMU mount shake more, or less, than the simulated ones.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._gain = torch.ones(env.num_envs, 3, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._gain[ids] = torch.empty_like(self._gain[ids]).uniform_(*self.cfg.params["gain_range"])

    def __call__(self, env: ManagerBasedRLEnv, gain_range: tuple[float, float]) -> torch.Tensor:
        return mdp.imu_ang_vel(env) * self._gain


def joint_pos_offset(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Joint positions as the servos report them: off by each joint's zero error (see the action term)."""
    return mdp.joint_pos_rel(env) - env.action_manager.get_term("joint_pos").joint_offset


def joint_vel_from_positions(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Joint speed as the Raspberry Pi measures it: the change of position over the last policy step."""
    previous = env.action_manager.get_term("joint_pos").previous_joint_pos
    return (env.scene["robot"].data.joint_pos.torch - previous) / env.step_dt
