# SPDX-License-Identifier: BSD-3-Clause

"""Extra reward terms for Trotter.

Each foot is a part of its lower-leg body, whose frame origin is at the knee. So these terms follow points on
the sole (``FOOT_SOLE_POINTS``) instead of the body origin.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from trotter_isaaclab.assets.trotter import FOOT_SOLE_POINTS

from .reference import ReferenceWalk

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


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


def progress(env: ManagerBasedRLEnv, command_name: str, axis: str) -> torch.Tensor:
    """How much of the asked speed the robot moves at, in the asked direction: 1 at exactly that speed, falling
    off again above it (0 at twice the speed), -1 to 1, and 0 if nothing is asked along ``axis`` (``"xy"`` or
    ``"yaw"``).

    Linear in the velocity, so the wobble of stepping averages out. The tracking rewards alone pay more for
    standing still than for turning on the spot.
    """
    data = env.scene["robot"].data
    command = env.command_manager.get_command(command_name)
    if axis == "xy":
        want, got = command[:, :2], data.root_lin_vel_b.torch[:, :2]
    else:
        want, got = command[:, 2:3], data.root_ang_vel_b.torch[:, 2:3]
    size = torch.linalg.norm(want, dim=1)
    share = (want * got).sum(1) / size.square().clamp(min=1.0e-6)
    share = torch.where(share > 1.0, 2.0 - share, share)  # faster than asked is a miss too
    return share.clamp(-1.0, 1.0) * (size > env.command_manager.get_term(command_name).cfg.moving_threshold)


def _moving(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """True where the robot is told to move or to turn."""
    return env.command_manager.get_term(command_name).moving


class track_cycle_velocity(ManagerTermBase):
    """``mdp.track_lin_vel_xy_exp`` (``axis`` "xy") or ``mdp.track_ang_vel_z_exp`` ("yaw"), on the velocity
    averaged over the last gait cycle.

    Walking without ankles, the body rocks sideways by several cm every cycle. Scoring each instant would punish
    the walk itself; over a whole cycle the rocking cancels out.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        frames = round(env.command_manager.get_term(cfg.params["command_name"]).cfg.gait_cycle / env.step_dt)
        size = 2 if cfg.params["axis"] == "xy" else 1
        self._samples = torch.zeros(env.num_envs, frames, size, device=env.device)
        self._count = torch.zeros(env.num_envs, device=env.device)
        self._next = 0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._samples[ids] = 0.0
        self._count[ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, command_name: str, axis: str, std: float) -> torch.Tensor:
        data = env.scene["robot"].data
        command = env.command_manager.get_command(command_name)
        if axis == "xy":
            want, got = command[:, :2], data.root_lin_vel_b.torch[:, :2]
        else:
            want, got = command[:, 2:3], data.root_ang_vel_b.torch[:, 2:3]
        self._samples[:, self._next] = got
        self._next = (self._next + 1) % self._samples.shape[1]
        self._count = (self._count + 1).clamp(max=self._samples.shape[1])
        average = self._samples.sum(dim=1) / self._count[:, None]
        return torch.exp(-(want - average).square().sum(dim=1) / std**2)


def _reference_now(env: ManagerBasedRLEnv, reference: ReferenceWalk, command_name: str):
    """The reference's joint angles and feet for the pose the robot should be in after this step."""
    term = env.command_manager.get_term(command_name)
    # the clock is moved on after the rewards, so this step's target is one step ahead of it
    return reference(term.command, (term.phase + env.step_dt / reference.cycle) % 1.0)


class imitation_joints(ManagerTermBase):
    """Reward joint angles like the reference walk's, while told to move: 0 to 1.

    Half from a narrow bell curve of ``std`` [rad] (root mean square over the joints), which only a walk that
    really follows gets, and half from one three times as wide, which already pulls from the straight-legged pose.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._reference = ReferenceWalk(env.scene["robot"].joint_names, env.device)

    def __call__(self, env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
        target = _reference_now(env, self._reference, command_name)[0]
        error = (env.scene["robot"].data.joint_pos.torch - target).square().mean(dim=1)
        reward = 0.5 * torch.exp(-error / std**2) + 0.5 * torch.exp(-error / (3 * std) ** 2)
        return reward * _moving(env, command_name)


class imitation_error(ManagerTermBase):
    """Mean distance [rad] of the joints from the reference walk's, while told to move.

    As a penalty, it pulls the same from far away as from close by; ``imitation_joints`` barely pulls from far.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._reference = ReferenceWalk(env.scene["robot"].joint_names, env.device)

    def __call__(self, env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
        target = _reference_now(env, self._reference, command_name)[0]
        return (env.scene["robot"].data.joint_pos.torch - target).abs().mean(dim=1) * _moving(env, command_name)


class imitation_contacts(ManagerTermBase):
    """1 when exactly the feet that are down in the reference walk are down, while told to move.

    ``sensor_cfg`` must select the left foot, then the right one.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._reference = ReferenceWalk(env.scene["robot"].joint_names, env.device)

    def __call__(self, env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
        sensor = env.scene.sensors[sensor_cfg.name]
        down = sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
        target = _reference_now(env, self._reference, command_name)[1]
        return (down == target).all(dim=1) * _moving(env, command_name)


def short_steps(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """``mdp.feet_air_time``, but steps taken while turning on the spot count too.

    At each touchdown, a swing shorter than ``threshold`` [s] costs. Only for a policy that already walks: one
    that is still learning takes only short steps, and stops stepping to avoid the cost.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    return torch.sum((air_time - threshold) * first_contact, dim=1) * _moving(env, command_name)


def stand_posture(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg, leg_angle: float = 0.0
) -> torch.Tensor:
    """Penalize leaving the standing pose, only while told to stand still.

    ``leg_angle`` [rad] moves the target of the thigh and knee joints away from the default pose.
    """
    asset = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos.torch - asset.data.default_joint_pos.torch
    legs = [i for i, name in enumerate(asset.joint_names) if "thigh" in name or "knee" in name]
    angle[:, legs] -= leg_angle
    return angle[:, asset_cfg.joint_ids].abs().sum(dim=1) * ~_moving(env, command_name)


def stand_tilted(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Penalize the body's tilt from upright (its sine), only while told to stand still.

    Unlike ``mdp.flat_orientation_l2`` (the sine squared), it still pulls when the tilt is small.
    """
    tilt = env.scene["robot"].data.projected_gravity_b.torch[:, :2]
    return tilt.norm(dim=1) * ~_moving(env, command_name)


def stand_level(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Reward a level body, only while told to stand still: 1 when level, falling off as the sine of the tilt
    grows past ``std``."""
    tilt = env.scene["robot"].data.projected_gravity_b.torch[:, :2]
    return torch.exp(-((tilt.norm(dim=1) / std) ** 2)) * ~_moving(env, command_name)


def feet_tilted(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg, tolerance: float
) -> torch.Tensor:
    """Penalize a sole on the ground for being more than ``tolerance`` [rad] from level. Free while in the air."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0
    sole = _sole_state(env, sensor_cfg, asset_cfg)[0]
    # normal of the sole, from two of its edges
    normal = torch.cross(sole[..., 2, :] - sole[..., 0, :], sole[..., 1, :] - sole[..., 0, :], dim=-1)
    tilt = torch.acos((normal[..., 2].abs() / normal.norm(dim=-1)).clamp(max=1.0))
    return torch.sum((tilt - tolerance).clamp(min=0.0) * in_contact, dim=1)


def feet_too_close(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_spacing: float) -> torch.Tensor:
    """Penalize the feet for being less than ``min_spacing`` [m] apart sideways, or crossed.

    ``asset_cfg`` must select the left foot, then the right one. Zero while the feet are far enough apart.
    """
    asset = env.scene[asset_cfg.name]
    feet = _names(asset.body_names, asset_cfg.body_ids)
    body_pos = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    local = body_pos.new_tensor([FOOT_SOLE_POINTS[name] for name in feet]).mean(dim=1).expand_as(body_pos)
    centers = body_pos + quat_apply(asset.data.body_link_quat_w.torch[:, asset_cfg.body_ids], local)
    # sideways distance in the robot's heading frame, negative when the feet are crossed
    spacing = quat_apply_inverse(yaw_quat(asset.data.root_quat_w.torch), centers[:, 0] - centers[:, 1])[:, 1]
    return (min_spacing - spacing).clamp(min=0.0)


def joint_bent_too_far(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, limit: float) -> torch.Tensor:
    """Penalize joints only for the part of their angle beyond ``limit`` [rad] from the standing pose."""
    asset = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos.torch - asset.data.default_joint_pos.torch
    return (angle[:, asset_cfg.joint_ids].abs() - limit).clamp(min=0.0).sum(dim=1)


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
    fall_off: bool = False,
) -> torch.Tensor:
    """Reward lifting the swing foot, up to ``target_height`` [m], while the other foot is on the ground.

    A foot's height is that of its lowest sole point. The swing foot is measured relative to the stance foot,
    not the world, because the policy is blind and the terrain is not flat. The reward is 0 to 1:
    ``clamp(swing_z - stance_z, 0, target_height) / target_height``, and only while exactly one foot touches
    the ground and it is told to move or turn. With ``fall_off`` it drops again above the target, to 0 at twice it.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    in_contact = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids] > 0.0  # (N, 2)
    foot_z = _sole_state(env, sensor_cfg, asset_cfg)[0][..., 2].min(dim=2)[0]  # (N, 2)

    # height of the foot that is off the ground minus the height of the one that is on it
    swing_z = torch.where(in_contact, torch.full_like(foot_z, -1.0e3), foot_z).max(dim=1)[0]
    stance_z = torch.where(in_contact, foot_z, torch.full_like(foot_z, -1.0e3)).max(dim=1)[0]
    lift = (swing_z - stance_z) / target_height
    if fall_off:
        lift = torch.where(lift > 1.0, 2.0 - lift, lift)
    clearance = lift.clamp(min=0.0, max=1.0)

    single_stance = in_contact.sum(dim=1) == 1
    return clearance * single_stance * _moving(env, command_name)
