# SPDX-License-Identifier: BSD-3-Clause

"""What the policy senses, imperfect in the ways the real robot's readings are."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ManagerTermBase, ObservationTermCfg

from isaaclab_tasks.core.velocity import mdp


class _Delay:
    """A reading as it was some time ago: each robot draws how long at each reset, from 0 to ``max_delay`` policy
    steps (at most 2), and gets the value in between two samples."""

    def __init__(self, num_envs: int, size: int, device: str):
        self.samples = torch.zeros(num_envs, 3, size, device=device)  # newest first
        self.draw = torch.zeros(num_envs, device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.step = -1

    def reset(self, env_ids):
        self.fresh[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env: ManagerBasedRLEnv, value: torch.Tensor, max_delay: float) -> torch.Tensor:
        if env.common_step_counter != self.step:  # one new sample per policy step
            self.step = env.common_step_counter
            self.samples = self.samples.roll(1, 1)
        self.samples[:, 0] = value
        if self.fresh.any():
            self.samples[self.fresh] = value[self.fresh, None]
            self.draw[self.fresh] = torch.rand_like(self.draw[self.fresh])
            self.fresh[:] = False
        delay = self.draw * max_delay
        newer = delay.long().clamp(max=1)
        rows = torch.arange(len(value), device=value.device)
        return torch.lerp(self.samples[rows, newer], self.samples[rows, newer + 1], (delay - newer)[:, None])


class _DelayedReading(ManagerTermBase):
    """An observation that arrives late by up to ``max_delay`` policy steps (0: not at all)."""

    size = 3

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._delay = _Delay(env.num_envs, self.size, env.device)

    def reset(self, env_ids=None):
        self._delay.reset(env_ids)


class imu_ang_vel_gain(_DelayedReading):
    """The gyro times a gain per axis, drawn for each robot at each reset.

    The real body and IMU mount shake more, or less, than the simulated ones.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._gain = torch.ones(env.num_envs, 3, device=env.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._gain[ids] = torch.empty_like(self._gain[ids]).uniform_(*self.cfg.params["gain_range"])

    def __call__(self, env: ManagerBasedRLEnv, gain_range: tuple[float, float], max_delay: float = 0.0) -> torch.Tensor:
        return self._delay(env, mdp.imu_ang_vel(env), max_delay) * self._gain


class imu_lin_acc_delayed(_DelayedReading):
    """The accelerometer, late.

    With ``tilt``, a tilt reading instead: which way is up, times 9.81 (what the accelerometer reads at rest), as
    the Pi works it out from gyro and accelerometer (GravityFilter in scripts/pi/pi_policy.py). The footsteps hardly
    reach it, but it can be off by up to ``TILT_ERROR`` either way, drawn at each reset.
    """

    TILT_ERROR = 0.052  # sine of 3 deg, about the Pi's filter while walking

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._error = torch.zeros(env.num_envs, 3, device=env.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._error[ids, :2] = torch.empty_like(self._error[ids, :2]).uniform_(-self.TILT_ERROR, self.TILT_ERROR)

    def __call__(self, env: ManagerBasedRLEnv, max_delay: float = 0.0, tilt: bool = False) -> torch.Tensor:
        if tilt:
            up = self._error - env.scene["robot"].data.projected_gravity_b.torch
            value = 9.81 * up / up.norm(dim=1, keepdim=True)
        else:
            value = mdp.imu_lin_acc(env)
        return self._delay(env, value, max_delay)


def gait_clock(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Where in the gait cycle the robot is, as (sine, cosine); (0, 0) while told to stand still.

    The Pi makes the same from the command (GaitClock in scripts/pi/pi_policy.py).
    """
    term = env.command_manager.get_term(command_name)
    angle = 2 * torch.pi * term.phase
    return torch.stack([torch.sin(angle), torch.cos(angle)], dim=1) * term.moving[:, None]


class joint_pos_offset(_DelayedReading):
    """Joint positions as the servos report them: late, and off by each joint's zero error (see the action term)."""

    size = 6

    def __call__(self, env: ManagerBasedRLEnv, max_delay: float = 0.0) -> torch.Tensor:
        offset = env.action_manager.get_term("joint_pos").joint_offset
        return self._delay(env, mdp.joint_pos_rel(env), max_delay) - offset


class joint_vel_from_positions(_DelayedReading):
    """Joint speed as the Raspberry Pi measures it: the change of position over the last policy step."""

    size = 6

    def __call__(self, env: ManagerBasedRLEnv, max_delay: float = 0.0) -> torch.Tensor:
        previous = env.action_manager.get_term("joint_pos").previous_joint_pos
        speed = (env.scene["robot"].data.joint_pos.torch - previous) / env.step_dt
        return self._delay(env, speed, max_delay)
