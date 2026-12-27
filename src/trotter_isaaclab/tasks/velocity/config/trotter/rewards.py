# SPDX-License-Identifier: BSD-3-Clause

"""Extra reward terms for Trotter.

Each foot is a part of its lower-leg body, whose frame origin is at the knee. So these terms follow points on
the sole (``FOOT_SOLE_POINTS``) instead of the body origin.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import quat_apply

from trotter_isaaclab.assets.trotter import FOOT_SOLE_POINTS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _names(all_names: list[str], ids) -> list[str]:
    """Names selected by ``ids``, which is either a slice (all bodies) or a list of indices."""
    return list(all_names[ids]) if isinstance(ids, slice) else [all_names[i] for i in ids]


def _sole_state(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    """World position and velocity of the sole points, both of shape (envs, feet, points, 3).

    ``sensor_cfg`` (contact sensor) and ``asset_cfg`` (robot) must select the same feet in the same order.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    feet = _names(asset.body_names, asset_cfg.body_ids)
    # a mismatch would silently reward the wrong foot
    if _names(contact_sensor.body_names, sensor_cfg.body_ids) != feet:
        raise RuntimeError(f"Contact sensor feet and robot feet differ in order: {feet}")

    body_pos = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids].unsqueeze(2)
    local = body_pos.new_tensor([FOOT_SOLE_POINTS[name] for name in feet]).expand(body_pos.shape[0], -1, -1, -1)
    quat = asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids].unsqueeze(2).expand(*local.shape[:-1], 4)
    offset = quat_apply(quat, local)
    lin_vel = asset.data.body_link_lin_vel_w.torch[:, asset_cfg.body_ids].unsqueeze(2)
    ang_vel = asset.data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids].unsqueeze(2).expand_as(offset)
    return body_pos + offset, lin_vel + torch.cross(ang_vel, offset, dim=-1)


class velocity_tracking_avg(ManagerTermBase):
    """Velocity tracking judged on the average of the last ``window_s`` seconds, not on the current instant.

    Rocking or twisting back and forth averages to zero, so it no longer counts as moving. With ``std`` this is
    the usual ``exp(-error² / std²)`` reward; without it, the plain error, for use as a penalty.
    ``axis`` is ``"xy"`` (linear velocity) or ``"yaw"`` (turn rate).
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        steps = round(cfg.params["window_s"] / env.step_dt)
        size = 2 if cfg.params["axis"] == "xy" else 1
        self._history = torch.zeros(env.num_envs, steps, size, device=env.device)
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self._history[env_ids] = 0.0
        self._count[env_ids] = 0

    def __call__(
        self, env: ManagerBasedRLEnv, command_name: str, axis: str, window_s: float, std: float | None = None
    ) -> torch.Tensor:
        data = env.scene["robot"].data
        velocity = data.root_lin_vel_b.torch[:, :2] if axis == "xy" else data.root_ang_vel_b.torch[:, 2:3]
        steps = self._history.shape[1]
        self._history[torch.arange(env.num_envs, device=env.device), self._count % steps] = velocity
        self._count += 1
        # early in an episode, average over what there is
        average = self._history.sum(dim=1) / self._count.clamp(max=steps).unsqueeze(1)

        command = env.command_manager.get_command(command_name)
        target = command[:, :2] if axis == "xy" else command[:, 2:3]
        error = torch.linalg.norm(target - average, dim=1)
        return error if std is None else torch.exp(-((error / std) ** 2))


def feet_slide_sole(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize the horizontal speed of each foot's lowest sole point while the foot is in contact.

    Like ``mdp.feet_slide``, but measured at the sole: a planted foot whose knee moves forward is not sliding.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    in_contact = forces.norm(dim=-1).max(dim=1)[0] > 1.0
    pos, vel = _sole_state(env, sensor_cfg, asset_cfg)
    lowest = pos[..., 2].argmin(dim=2, keepdim=True)
    speed = vel[..., :2].norm(dim=-1).gather(2, lowest).squeeze(2)
    return torch.sum(speed * in_contact, dim=1)


def feet_swing_clearance(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    target_height: float,
) -> torch.Tensor:
    """Reward lifting the swing foot, up to ``target_height`` [m], while the other foot is on the ground.

    A foot's height is that of its lowest sole point. The swing foot is measured relative to the stance foot,
    not the world, because the policy is blind and the terrain is not flat. The reward is 0 to 1:
    ``clamp(swing_z - stance_z, 0, target_height) / target_height``, and only while exactly one foot touches
    the ground and the commanded speed is above 0.1 m/s.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0  # (N, 2)
    foot_z = _sole_state(env, sensor_cfg, asset_cfg)[0][..., 2].min(dim=2)[0]  # (N, 2)

    # height of the foot that is off the ground minus the height of the one that is on it
    swing_z = torch.where(in_contact, torch.full_like(foot_z, -1.0e3), foot_z).max(dim=1)[0]
    stance_z = torch.where(in_contact, foot_z, torch.full_like(foot_z, -1.0e3)).max(dim=1)[0]
    clearance = (swing_z - stance_z).clamp(min=0.0, max=target_height) / target_height

    single_stance = in_contact.sum(dim=1) == 1
    moving = torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return clearance * single_stance * moving
