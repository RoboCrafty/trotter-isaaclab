# SPDX-License-Identifier: BSD-3-Clause

"""Trotter robot: the USD asset, the servo (actuator) model, and the standing pose.

This file only answers "what is the robot?". Walking, rewards and training live in the task.

The robot has 6 position-controlled servos, 3 per leg (no ankles):

* ``joint_thigh_{left,right}``: hip pitch (swings the leg forward/back)
* ``joint_hip_{left,right}``:   hip roll
* ``joint_knee_{left,right}``

Note the XML names the joints and the bodies on opposite sides: the ``*_left`` joints sit on the
bodies called ``hip_right`` etc. Always select joints by their joint names.
"""

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

##
# Asset
##

# src/trotter_isaaclab/assets/trotter.py -> parents[3] is the repository root.
TROTTER_USD_PATH = str(Path(__file__).resolve().parents[3] / "trotter_description" / "isaac" / "robot" / "robot.usda")
"""USD converted from ``trotter_description/robot.xml`` with Isaac Lab's MJCF importer."""

FOOT_SOLE_POINTS = {
    "lower_leg_link": (
        (0.1528, 0.0181, -0.0336),
        (0.1528, 0.0181, 0.0015),
        (0.1405, -0.0375, -0.0296),
        (0.1405, -0.0375, -0.0025),
    ),
    "lower_leg_link_2": (
        (0.0181, -0.1528, -0.0015),
        (0.0181, -0.1528, 0.0336),
        (-0.0375, -0.1405, 0.0025),
        (-0.0375, -0.1405, 0.0296),
    ),
}
"""Corners of each sole [m] in its lower-leg body frame, taken from ``feet_sole.stl`` (the TPU sole). There is no
foot body."""

##
# Servo model: Feetech STS3215 @ 7.4 V
##
# Manufacturer datasheet values at 7.4 V:
#   ST-3215-C044 (1:191): stall 27.4 kg.cm, no-load 0.116 s per 60 deg, stall current 3.8 A
#   ST-3215-C046 (1:147): stall 14.4 kg.cm, no-load 0.094 s per 60 deg, stall current 3.3 A
KGCM_TO_NM = 0.0980665
SIXTY_DEG = math.radians(60.0)

STALL_TORQUE_1_191 = 27.4 * KGCM_TO_NM  # [N.m] = 2.69, hips and thighs
STALL_TORQUE_1_147 = 14.4 * KGCM_TO_NM  # [N.m] = 1.41, knees
NO_LOAD_SPEED_1_191 = SIXTY_DEG / 0.116  # [rad/s] = 9.03
NO_LOAD_SPEED_1_147 = SIXTY_DEG / 0.094  # [rad/s] = 11.14

TORQUE_DERATE = 0.70
"""Fraction of the datasheet torque we allow. The battery sags under load, so peak torque is not available."""

# Joint-level PD gains. NOT the firmware kp (32): that is in servo-internal units and does not map directly
# to N.m/rad. These are initial guesses to be fitted from the recorded trajectories.
STIFFNESS = 5.0  # [N.m/rad]
DAMPING = 0.15  # [N.m.s/rad]

HIP_THIGH_SERVO_CFG = DCMotorCfg(
    joint_names_expr=["joint_thigh_.*", "joint_hip_.*"],
    saturation_effort=TORQUE_DERATE * STALL_TORQUE_1_191,
    actuator_effort_limit=TORQUE_DERATE * STALL_TORQUE_1_191,
    actuator_velocity_limit=NO_LOAD_SPEED_1_191,
    stiffness=STIFFNESS,
    damping=DAMPING,
)
"""STS3215 1:191 servos: the four hip-pitch and hip-roll joints."""

KNEE_SERVO_CFG = DCMotorCfg(
    joint_names_expr=["joint_knee_.*"],
    saturation_effort=TORQUE_DERATE * STALL_TORQUE_1_147,
    actuator_effort_limit=TORQUE_DERATE * STALL_TORQUE_1_147,
    actuator_velocity_limit=NO_LOAD_SPEED_1_147,
    stiffness=STIFFNESS,
    damping=DAMPING,
)
"""STS3215 1:147 servos: the two knees."""

##
# Robot
##

TROTTER_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=TROTTER_USD_PATH,
        activate_contact_sensors=True,
        # the converted USD has self-collision off, which lets the feet pass through each other
        articulation_props=[NewtonArticulationCfg(self_collision_enabled=True)],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Measured in simulation: with all joints at 0 the robot rests with its base frame at z = 0.335 m
        # (the USD base frame is higher than the XML's 0.18). Spawn about 1 cm above that, never below it:
        # spawning with the feet inside the ground launches the robot.
        pos=(0.0, 0.0, 0.344),
        joint_pos={".*": 0.0},
    ),
    actuators={"hip_thigh": HIP_THIGH_SERVO_CFG, "knee": KNEE_SERVO_CFG},
    soft_joint_pos_limit_factor=0.95,
)
"""Trotter with the derated STS3215 servo model."""
