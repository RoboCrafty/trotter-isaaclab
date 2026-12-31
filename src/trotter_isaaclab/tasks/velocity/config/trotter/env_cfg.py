# SPDX-License-Identifier: BSD-3-Clause

"""Velocity-tracking task for Trotter, on rough terrain and (for debugging) on flat ground.

Starts from Isaac Lab's stock locomotion velocity task and changes only what differs for this robot:

* The policy only sees what Trotter's IMU can measure: angular velocity and linear acceleration. There is
  no base linear velocity. The (simulation-only) critic still gets it as a privileged observation.
* The robot here is the easy one: identical robots, no command delay, very little sensor noise, no pushes. It is
  where the gait is learned; scripts/train_stages.py then adds one difficulty at a time.
* Biped rewards, small command ranges: the robot weighs about 1.2 kg.
"""

import math

from isaaclab_visualizers.viser import ViserBackendCfg

from isaaclab.managers import CurriculumTermCfg as CurrTerm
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

from .actions import DelayedJointPositionActionCfg
from .commands import MixedVelocityCommandCfg
from .observations import imu_ang_vel_gain, imu_lin_acc_delayed, joint_pos_offset, joint_vel_from_positions
from .rewards import (
    feet_slide_sole,
    feet_swing_clearance,
    feet_tilted,
    feet_too_close,
    joint_bent_too_far,
    progress,
    short_steps,
    stand_level,
    stand_posture,
    stand_tilted,
    stand_uneven,
)
from .terrain import TROTTER_ROUGH_TERRAINS_CFG

# --- walking style (see the rewards in TrotterRoughEnvCfg) ---
FOOT_CLEARANCE = 0.03
"""Swing foot height above the stance foot that earns the full clearance reward [m]. Stairs go up to 4 cm."""

STEP_TIME = 0.3
"""Single-stance duration that earns the full air-time reward [s]. Natural step time scaled to Trotter's size
(about 0.3 s from leg-length scaling of human walking; ANYmal-sized defaults give shorter, faster steps)."""

STEPS_PER_ITERATION = 24  # must match num_steps_per_env in the PPO config

# --- schedule of the first stage (learning to walk), in iterations: (start, end) of each linear ramp ---
# Later stages (scripts/train_stages.py) resume a walking policy and mark all of these as done.
STEP_RAMP = (0, 1500)  # higher, longer steps without sliding
POSTURE_RAMP = (1500, 2500)  # feet apart and flat, legs not over-bent, standing pose
SHORT_STEP_RAMP = (2000, 3500)  # fine short steps, once it walks: a robot that still shuffles would stop stepping
SPEED_RAMP = (2500, 3500)  # faster commands

VISER_PORT = 8081
"""Port of the browser viewer (Isaac Lab's default is 8080)."""

# --- posture: penalties that are zero inside these limits, so normal walking and standing cost nothing ---
MIN_FOOT_SPACING = 0.13
"""Smallest sideways distance between the feet before it costs [m]. Standing, they are 0.2 m apart."""

THIGH_LIMIT = math.radians(35.0)
KNEE_LIMIT = math.radians(55.0)
"""Largest thigh and knee angles from the standing pose before it costs [rad]."""

FOOT_TILT_LIMIT = math.radians(10.0)
"""Tilt of a sole on the ground before it costs [rad]. There is no ankle, so this also limits how far the shin leans."""

COMMAND_LIMITS = {"lin_vel_x": (0.3, 0.4), "lin_vel_y": (0.2, 0.4), "ang_vel_z": (0.8, 1.0)}
"""Largest commanded speed in either direction [m/s, m/s, rad/s]: (at the start of a run, after the ramp)."""

HISTORY = 4
"""Samples of each sensor reading and action the policy gets (the current one and 3 before), so that it can
tell what is still on its way to the servos. The command is given once."""

VISIBLE_ENVS = 16
"""How many robots the viewer draws. Training still uses all of them."""

# Prim paths inside one environment. The converted USD nests every body under the previous one.
ROBOT = "{ENV_REGEX_NS}/Robot"
BASE_BODY = "base_link"
FOOT_BODIES = "lower_leg_link.*"  # lower_leg_link and lower_leg_link_2: the feet are part of the lower legs


@configclass
class TrotterPolicyObsCfg(ObsGroup):
    """What the real robot can measure (and nothing else)."""

    # max_delay: how late a reading can be [policy steps of 20 ms]; 0 until a stage raises it (train_stages.py)
    imu_ang_vel = ObsTerm(
        func=imu_ang_vel_gain,
        params={"gain_range": (1.0, 1.0), "max_delay": 0.0},
        noise=Unoise(n_min=-0.05, n_max=0.05),
        history_length=HISTORY,
    )
    imu_lin_acc = ObsTerm(
        func=imu_lin_acc_delayed,
        params={"max_delay": 0.0, "tilt": False},
        noise=Unoise(n_min=-0.2, n_max=0.2),
        history_length=HISTORY,
    )
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(
        func=joint_pos_offset,
        params={"max_delay": 0.0},
        noise=Unoise(n_min=-0.01, n_max=0.01),
        history_length=HISTORY,
    )
    # from positions, as the Pi measures it: the servos' own speed reading lags too much
    joint_vel = ObsTerm(
        func=joint_vel_from_positions,
        params={"max_delay": 0.0},
        noise=Unoise(n_min=-0.05, n_max=0.05),
        history_length=HISTORY,
    )
    actions = ObsTerm(func=mdp.last_action, history_length=HISTORY)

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
        self.actions.joint_pos = DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=[".*"],
            scale=0.25,
            use_default_offset=True,
        )

        # --- commands: a small, slow robot ---
        # the stock commands, plus single-direction ones (off until rel_single_envs is raised: see train_stages.py)
        stock = self.commands.base_velocity
        self.commands.base_velocity = MixedVelocityCommandCfg(
            asset_name=stock.asset_name,
            resampling_time_range=stock.resampling_time_range,
            debug_vis=stock.debug_vis,
            ranges=stock.ranges,
        )
        cmd = self.commands.base_velocity
        cmd.heading_command = False
        cmd.rel_standing_envs = 0.1  # fraction of envs told to stand still, so standing gets practiced
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = [
            (-start, start) for start, _ in COMMAND_LIMITS.values()
        ]

        # --- rewards: biped version of the stock set ---
        r = self.rewards
        r.track_lin_vel_xy_exp.weight = 1.5
        r.track_lin_vel_xy_exp.params["std"] = 0.2
        r.track_ang_vel_z_exp.weight = 0.75
        r.track_ang_vel_z_exp.params["std"] = 0.3
        # pays for moving the way that was asked; off until a stage raises the weights (see train_stages.py)
        r.progress_lin = RewTerm(func=progress, weight=0.0, params={"command_name": "base_velocity", "axis": "xy"})
        r.progress_ang = RewTerm(func=progress, weight=0.0, params={"command_name": "base_velocity", "axis": "yaw"})
        r.flat_orientation_l2.weight = -2.0
        r.dof_torques_l2.weight = -0.005  # torques here are ~0.5 N.m, not ~50
        r.action_rate_l2.weight = -0.02
        r.undesired_contacts = None
        # ramped from 0.2 s to STEP_TIME: longer single stance means fewer, longer steps
        r.feet_air_time = RewTerm(
            func=mdp.feet_air_time_positive_biped,
            weight=1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES),
                "command_name": "base_velocity",
                "threshold": 0.2,
            },
        )
        # weight ramped from -0.1 to -1.0
        r.feet_slide = RewTerm(
            func=feet_slide_sole,
            weight=-0.1,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES),
                "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES),
            },
        )
        # weight ramped from 0.01 to 0.5 (a term with weight 0 is never evaluated)
        r.feet_clearance = RewTerm(
            func=feet_swing_clearance,
            weight=0.01,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES),
                "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES),
                "target_height": FOOT_CLEARANCE,
                "fall_off": False,
            },
        )
        r.joint_deviation_hip_roll = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint_hip_.*"])},
        )
        # costs each step shorter than STEP_TIME (ramped from 0.01 to 8), only once it walks: see short_steps
        r.feet_short_steps = RewTerm(
            func=short_steps,
            weight=0.01,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES),
                "command_name": "base_velocity",
                "threshold": STEP_TIME,
            },
        )
        # weights ramped from -0.5 to -5 and from -0.1 to -1
        r.feet_too_close = RewTerm(
            func=feet_too_close,
            weight=-0.5,
            params={
                # left foot first, then right
                "asset_cfg": SceneEntityCfg(
                    "robot", body_names=["lower_leg_link", "lower_leg_link_2"], preserve_order=True
                ),
                "min_spacing": MIN_FOOT_SPACING,
            },
        )
        r.thigh_bent_too_far = RewTerm(
            func=joint_bent_too_far,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint_thigh_.*"]), "limit": THIGH_LIMIT},
        )
        r.knee_bent_too_far = RewTerm(
            func=joint_bent_too_far,
            weight=-0.1,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["joint_knee_.*"]), "limit": KNEE_LIMIT},
        )
        # weights ramped from -0.05 to -0.5 and from -0.1 to -1
        r.stand_posture = RewTerm(
            func=stand_posture,
            weight=-0.05,
            params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot"), "leg_angle": 0.0},
        )
        # off until a stage raises the weights (see train_stages.py)
        r.stand_tilted = RewTerm(func=stand_tilted, weight=0.0, params={"command_name": "base_velocity"})
        r.stand_level = RewTerm(
            func=stand_level, weight=0.0, params={"command_name": "base_velocity", "std": math.sin(math.radians(5.0))}
        )
        r.feet_tilted = RewTerm(
            func=feet_tilted,
            weight=-0.1,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_BODIES),
                "asset_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES),
                "tolerance": FOOT_TILT_LIMIT,
            },
        )
        # off until a run raises it (train_stages.py, "softhips_effort"): leaning on the hips costs
        r.hip_torques = RewTerm(
            func=mdp.joint_torques_l2,
            weight=0.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="joint_hip_.*")},
        )
        r.stand_uneven = RewTerm(func=stand_uneven, weight=0.0, params={"command_name": "base_velocity"})
        r.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-20.0)

        # --- curriculum: one change at a time, see the schedule at the top of the file ---
        def ramp(address: str, start: float, end: float, phase: tuple[int, int]) -> CurrTerm:
            return CurrTerm(
                func=mdp.modify_term_cfg,
                params={
                    "address": address,
                    "modify_fn": mdp.set_value_linearly,
                    "modify_params": {
                        "initial_value": start,
                        "final_value": end,
                        "start_step": phase[0] * STEPS_PER_ITERATION,
                        "end_step": phase[1] * STEPS_PER_ITERATION,
                    },
                },
            )

        c = self.curriculum
        c.feet_slide_ramp = ramp("rewards.feet_slide.weight", -0.1, -1.0, STEP_RAMP)
        c.feet_clearance_ramp = ramp("rewards.feet_clearance.weight", 0.01, 0.5, STEP_RAMP)
        c.step_time_ramp = ramp("rewards.feet_air_time.params.threshold", 0.2, STEP_TIME, STEP_RAMP)
        c.short_steps_ramp = ramp("rewards.feet_short_steps.weight", 0.01, 8.0, SHORT_STEP_RAMP)
        c.feet_spacing_ramp = ramp("rewards.feet_too_close.weight", -0.5, -5.0, POSTURE_RAMP)
        c.thigh_bend_ramp = ramp("rewards.thigh_bent_too_far.weight", -0.1, -1.0, POSTURE_RAMP)
        c.knee_bend_ramp = ramp("rewards.knee_bent_too_far.weight", -0.1, -1.0, POSTURE_RAMP)
        c.stand_posture_ramp = ramp("rewards.stand_posture.weight", -0.05, -0.5, POSTURE_RAMP)
        c.flat_feet_ramp = ramp("rewards.feet_tilted.weight", -0.1, -1.0, POSTURE_RAMP)
        for axis, (start, end) in COMMAND_LIMITS.items():
            for i, sign in enumerate((-1.0, 1.0)):
                address = f"commands.base_velocity.ranges.{axis}[{i}]"
                setattr(c, f"{axis}_{i}", ramp(address, sign * start, sign * end, SPEED_RAMP))

        # --- terminations: the base touching the ground ends the episode ---
        self.terminations.base_contact.params["sensor_cfg"].body_names = [BASE_BODY]

        # --- events ---
        # Every robot is the same here, and nothing pushes it. The terms that vary robots are set to do nothing
        # (factors 1, shifts 0), so that the later stages only have to widen their ranges.
        e = self.events
        e.physics_material.params["static_friction_range"] = (0.5, 1.0)
        e.physics_material.params["dynamic_friction_range"] = (0.4, 0.9)
        e.add_base_mass.params["asset_cfg"].body_names = ".*"
        e.add_base_mass.params["mass_distribution_params"] = (1.0, 1.0)
        e.base_com.params["asset_cfg"].body_names = BASE_BODY
        e.base_com.params["com_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
        e.link_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["hip_.*", "ac.*", "lower_leg_link.*"]),
                "com_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
            },
        )
        e.servo_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (1.0, 1.0),
                "damping_distribution_params": (1.0, 1.0),
                "operation": "scale",
            },
        )
        # the hips alone, drawn again after the above: the real ones move less than the simulated ones
        e.hip_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names="joint_hip_.*"),
                "stiffness_distribution_params": (1.0, 1.0),
                "operation": "scale",
            },
        )
        e.joint_friction = EventTerm(
            func=mdp.randomize_joint_parameters,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "friction_distribution_params": (1.0, 1.0),
                "armature_distribution_params": (1.0, 1.0),
                "operation": "scale",
            },
        )
        e.base_external_force_torque.params["asset_cfg"].body_names = BASE_BODY
        e.reset_base.params["pose_range"] = {
            "x": (-0.2, 0.2),
            "y": (-0.2, 0.2),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (-math.pi, math.pi),
        }
        e.reset_base.params["velocity_range"] = {k: (-0.1, 0.1) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        e.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0)},
        )
        e.push_robot.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "roll", "pitch", "yaw")}

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 16
        # play with the final command limits (the ramp would start again from the narrow ones)
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = [
            (-end, end) for _, end in COMMAND_LIMITS.values()
        ]
        for axis in COMMAND_LIMITS:
            for i in range(2):
                setattr(self.curriculum, f"{axis}_{i}", None)


@configclass
class TrotterFlatEnvCfg(TrotterRoughEnvCfg):
    """Trotter velocity tracking on a flat plane, for debugging."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.curriculum.terrain_levels = None
