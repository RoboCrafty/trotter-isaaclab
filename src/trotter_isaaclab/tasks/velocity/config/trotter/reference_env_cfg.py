# SPDX-License-Identifier: BSD-3-Clause

"""Walk like the reference: the velocity task, rewarded for copying the walk in reference_walk.npz.

The policy also gets the gait clock. scripts/train_reference.py trains it from scratch: first without the robot's
imperfections (see __post_init__), which are all on here, then with them.
"""

import copy
import math

import numpy as np

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp

from .env_cfg import STEPS_PER_ITERATION, TrotterRoughEnvCfg
from .observations import gait_clock
from .reference import TABLE, reset_joints_to_reference
from .rewards import imitation_contacts, imitation_error, imitation_joints, track_cycle_velocity

COMMANDS = {"lin_vel_x": 0.2, "lin_vel_y": 0.12, "ang_vel_z": 0.8}
"""Largest commanded speed either way [m/s, m/s, rad/s]: what the reference covers."""

STIFFNESS = 15.0  # [N.m/rad], about servo gain 30
ACTION_RATE_RAMP = (1000, 3000)  # iterations: (start, end)


def _both(amount: float) -> tuple[float, float]:
    return -amount, amount


@configclass
class TrotterReferenceEnvCfg(TrotterRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # --- robot: servos as stiff as the real ones at gain 30 ---
        actuators = {k: v.replace(stiffness=STIFFNESS) for k, v in self.scene.robot.actuators.items()}
        self.scene.robot = self.scene.robot.replace(actuators=actuators)

        # --- ground: flat with slopes and bumps up to 1 cm, no stairs ---
        terrains = copy.deepcopy(self.scene.terrain.terrain_generator.sub_terrains)
        terrains["pyramid_stairs"].proportion = terrains["pyramid_stairs_inv"].proportion = 0.0
        terrains["random_rough"].noise_range = (0.003, 0.01)
        terrains["boxes"].grid_height_range = (0.0025, 0.005)
        self.scene.terrain.terrain_generator.sub_terrains = terrains

        # --- commands, and the gait clock that goes with them ---
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = [_both(v) for v in COMMANDS.values()]
        cmd.resampling_time_range = (5.0, 5.0)  # often enough to practise setting off and stopping
        cmd.rel_standing_envs = 0.2
        cmd.rel_single_envs = 0.5
        cmd.single_min = 0.6
        cmd.score_scale = (COMMANDS["lin_vel_x"], COMMANDS["ang_vel_z"])
        cmd.moving_threshold = 0.05
        cmd.gait_cycle = float(np.load(TABLE)["cycle"])
        self.observations.policy.gait_clock = ObsTerm(func=gait_clock, params={"command_name": "base_velocity"})

        # --- the real robot's imperfections ---
        action = self.actions.joint_pos
        action.max_delay = 2  # 0 to 40 ms
        action.max_joint_offset = math.radians(3.0)
        action.max_joint_play = math.radians(1.5)

        obs = self.observations.policy
        for term, noise in (("imu_ang_vel", 0.1), ("imu_lin_acc", 0.3), ("joint_pos", 0.01), ("joint_vel", 0.25)):
            getattr(obs, term).noise.n_min, getattr(obs, term).noise.n_max = _both(noise)
        obs.imu_ang_vel.params["gain_range"] = (0.7, 1.7)
        obs.imu_ang_vel.params["max_delay"] = obs.imu_lin_acc.params["max_delay"] = 1.5
        obs.joint_pos.params["max_delay"] = obs.joint_vel.params["max_delay"] = 0.5
        obs.imu_lin_acc.params["tilt"] = True

        e = self.events
        e.add_base_mass.params["mass_distribution_params"] = (0.8, 1.2)
        e.base_com.params["com_range"] = {"x": (-0.045, 0.015), "y": _both(0.015), "z": _both(0.015)}
        e.link_com.params["com_range"] = {axis: _both(0.01) for axis in "xyz"}
        e.servo_gains.params["stiffness_distribution_params"] = (0.7, 1.3)
        e.servo_gains.params["damping_distribution_params"] = (0.7, 1.3)
        e.hip_gains.params["stiffness_distribution_params"] = (0.5, 1.1)
        e.joint_friction.params["friction_distribution_params"] = (0.5, 2.5)
        e.joint_friction.params["armature_distribution_params"] = (0.7, 1.3)
        e.reset_base.params["pose_range"]["roll"] = e.reset_base.params["pose_range"]["pitch"] = _both(0.1)
        e.push_robot.interval_range_s = (5.0, 10.0)
        e.push_robot.params["velocity_range"] = {
            "x": _both(0.3),
            "y": _both(0.3),
            "roll": _both(0.4),
            "pitch": _both(0.4),
            "yaw": _both(0.4),
        }

        # --- rewards ---
        r = self.rewards
        command = {"command_name": "base_velocity"}
        r.imitation_joints = RewTerm(func=imitation_joints, weight=2.0, params={**command, "std": 0.12})
        # copying: the bell curve alone barely pulls from far off, and the policy walks with straight legs. So also a
        # penalty that grows with the error, a reward for staying up (or falling would pay), and starting bent.
        r.imitation_error = RewTerm(func=imitation_error, weight=-4.0, params=command)
        r.alive = RewTerm(func=mdp.is_alive, weight=1.0)
        self.events.reset_robot_joints = EventTerm(
            func=reset_joints_to_reference, mode="reset", params={"position_range": (-0.1, 0.1), "blend": 1.0}
        )
        feet = SceneEntityCfg("contact_forces", body_names=["lower_leg_link", "lower_leg_link_2"], preserve_order=True)
        r.imitation_contacts = RewTerm(func=imitation_contacts, weight=1.0, params={**command, "sensor_cfg": feet})
        r.track_lin_vel_xy_exp = RewTerm(
            func=track_cycle_velocity, weight=1.5, params={**command, "axis": "xy", "std": 0.12}
        )
        r.track_ang_vel_z_exp = RewTerm(
            func=track_cycle_velocity, weight=0.75, params={**command, "axis": "yaw", "std": 0.3}
        )
        r.progress_lin.weight = r.progress_ang.weight = 1.0
        r.flat_orientation_l2.weight = -4.0
        r.stand_tilted.weight = -4.0
        r.stand_level.weight = 1.0
        r.stand_posture.params["leg_angle"] = -0.105
        # the reference decides the steps, the foot height, the hips and how the soles tilt
        r.feet_air_time = r.feet_short_steps = r.feet_clearance = None
        r.joint_deviation_hip_roll = r.feet_tilted = None

        c = self.curriculum
        c.step_time_ramp = c.short_steps_ramp = c.feet_clearance_ramp = c.flat_feet_ramp = None
        for axis in COMMANDS:
            setattr(c, f"{axis}_0", None)
            setattr(c, f"{axis}_1", None)
        c.stand_posture_ramp.params["modify_params"]["final_value"] = -1.0
        c.feet_slide_ramp.params["modify_params"]["final_value"] = -0.5
        c.action_rate_ramp = CurrTerm(
            func=mdp.modify_term_cfg,
            params={
                "address": "rewards.action_rate_l2.weight",
                "modify_fn": mdp.set_value_linearly,
                "modify_params": {
                    "initial_value": -0.02,
                    "final_value": -0.15,
                    "start_step": ACTION_RATE_RAMP[0] * STEPS_PER_ITERATION,
                    "end_step": ACTION_RATE_RAMP[1] * STEPS_PER_ITERATION,
                },
            },
        )

    def play_mode(self):
        super().play_mode()
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = [_both(v) for v in COMMANDS.values()]
