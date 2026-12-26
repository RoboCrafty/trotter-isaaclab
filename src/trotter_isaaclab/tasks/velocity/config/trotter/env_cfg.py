# SPDX-License-Identifier: BSD-3-Clause

"""Velocity-tracking task for Trotter, on rough terrain and (for debugging) on flat ground.

Starts from Isaac Lab's stock locomotion velocity task and changes only what differs for this robot:

* The policy only sees what Trotter's IMU can measure: angular velocity and linear acceleration. There is
  no base linear velocity. The (simulation-only) critic still gets it as a privileged observation.
* Joint velocity noise is small; servo latency will be added later as a separate step.
* Biped rewards, small command ranges, and gentler pushes: the robot weighs about 1.2 kg.
"""

import math

from isaaclab_visualizers.viser import ViserBackendCfg

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ImuCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

from trotter_isaaclab.assets.trotter import TROTTER_CFG

from .terrain import TROTTER_ROUGH_TERRAINS_CFG

VISER_PORT = 8081
"""Port of the browser viewer (Isaac Lab's default is 8080)."""

VISIBLE_ENVS = 16
"""How many robots the viewer draws. Training still uses all of them."""

# Prim paths inside one environment. The converted USD nests every body under the previous one.
ROBOT = "{ENV_REGEX_NS}/Robot"
BASE_BODY = "base_link"
FOOT_BODIES = "lower_leg_link.*"  # lower_leg_link and lower_leg_link_2: the feet are part of the lower legs


@configclass
class TrotterPolicyObsCfg(ObsGroup):
    """What the real robot can measure (and nothing else)."""

    imu_ang_vel = ObsTerm(func=mdp.imu_ang_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
    imu_lin_acc = ObsTerm(func=mdp.imu_lin_acc, noise=Unoise(n_min=-0.2, n_max=0.2))
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.05, n_max=0.05))
    actions = ObsTerm(func=mdp.last_action)

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class TrotterCriticObsCfg(ObsGroup):
    """Privileged, simulation-only observations for the critic. Never used by the actor."""

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class TrotterObservationsCfg:
    policy: TrotterPolicyObsCfg = TrotterPolicyObsCfg()
    critic: TrotterCriticObsCfg = TrotterCriticObsCfg()


@configclass
class TrotterRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Trotter velocity tracking on rough terrain."""

    observations: TrotterObservationsCfg = TrotterObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # --- scene: rough terrain, Trotter, IMU on the base ---
        self.scene.robot = TROTTER_CFG.replace(prim_path=f"{ROBOT}")
        # a copy, because play_mode() modifies it
        self.scene.terrain.terrain_generator = TROTTER_ROUGH_TERRAINS_CFG.replace(curriculum=True)
        # the policy is blind: no height scan
        self.scene.height_scanner = None
        self.scene.imu = ImuCfg(prim_path=f"{ROBOT}/Geometry/{BASE_BODY}", update_period=0.0)
        # contacts on the base (for termination) and the feet
        self.scene.contact_forces.prim_path = f"{ROBOT}/Geometry/.*"

        # --- simulation / camera (tiny robot) ---
        # Solver buffers (njmax/nconmax) are left at the base task's defaults (1000/300). The small values used by
        # ANYmal's flat config (60/25) overflow with Trotter's many mesh colliders and the solver drops constraints.
        camera = self.sim.visualizer_cfgs.cameras[0]
        camera.eye = (0.7, -0.9, 0.45)
        camera.lookat = (0.0, 0.0, 0.1)
        # browser viewer (--viz viser) listens on VISER_PORT; forward it with: ssh -N -L 8081:127.0.0.1:8081 <host>
        self.sim.visualizer_cfgs.backend = MultiBackendVisualizerCfg(viser=ViserBackendCfg(port=VISER_PORT))
        # draw only the first few robots; the default (None) draws all of them, which makes the viewer lag at 4096 envs
        self.sim.visualizer_cfgs.max_visible_envs = VISIBLE_ENVS

        # --- actions: servo position targets around the standing pose ---
        self.actions.joint_pos.scale = 0.25

        # --- commands: a small, slow robot ---
        cmd = self.commands.base_velocity
        cmd.heading_command = False
        cmd.rel_standing_envs = 0.02  # fraction of envs told to stand still (Isaac Lab default)
        cmd.ranges.lin_vel_x = (-0.3, 0.3)
        cmd.ranges.lin_vel_y = (-0.2, 0.2)
        cmd.ranges.ang_vel_z = (-0.8, 0.8)

        # --- rewards: biped version of the stock set ---
        r = self.rewards
        r.track_lin_vel_xy_exp.weight = 1.5
        r.track_lin_vel_xy_exp.params["std"] = 0.2
        r.track_ang_vel_z_exp.weight = 0.75
        r.track_ang_vel_z_exp.params["std"] = 0.3
        r.flat_orientation_l2.weight = -2.0
        r.dof_torques_l2.weight = -0.005  # torques here are ~0.5 N.m, not ~50
        r.action_rate_l2.weight = -0.02
        r.undesired_contacts = None
        r.feet_air_time = RewTerm(
            func=mdp.feet_air_time_positive_biped,
            weight=1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES),
                "command_name": "base_velocity",
                "threshold": 0.2,
            },
        )
        r.feet_slide = RewTerm(
            func=mdp.feet_slide,
            weight=-0.1,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES),
                "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES),
            },
        )
        r.joint_deviation_hip_roll = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint_hip_.*"])},
        )
        r.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-20.0)

        # --- terminations: the base touching the ground ends the episode ---
        self.terminations.base_contact.params["sensor_cfg"].body_names = [BASE_BODY]

        # --- events ---
        e = self.events
        e.physics_material.params["static_friction_range"] = (0.5, 1.0)
        e.physics_material.params["dynamic_friction_range"] = (0.4, 0.9)
        e.add_base_mass.params["asset_cfg"].body_names = BASE_BODY
        e.add_base_mass.params["mass_distribution_params"] = (0.85, 1.15)
        e.base_com.params["asset_cfg"].body_names = BASE_BODY
        e.base_com.params["com_range"] = {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.005, 0.005)}
        e.base_external_force_torque.params["asset_cfg"].body_names = BASE_BODY
        e.reset_base.params["pose_range"] = {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (-math.pi, math.pi)}
        e.reset_base.params["velocity_range"] = {k: (-0.1, 0.1) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        e.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0)},
        )
        e.push_robot.params["velocity_range"] = {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 16


@configclass
class TrotterFlatEnvCfg(TrotterRoughEnvCfg):
    """Trotter velocity tracking on a flat plane, for debugging."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
