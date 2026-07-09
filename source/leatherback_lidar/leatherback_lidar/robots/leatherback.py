# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Leatherback Ackermann-drive robot articulation configuration.

The Leatherback is a 1/5-scale Ackermann RC car with:
  - 4-wheel drive (all wheels driven by velocity targets)
  - 2-axis front steering (knuckle joints, position targets)
  - Rigid chassis body with a front-mounted 360-degree LiDAR prim

Joint names
-----------
Drive wheels  : Wheel__Knuckle__Front_Left, Wheel__Knuckle__Front_Right,
                Wheel__Upright__Rear_Left,  Wheel__Upright__Rear_Right
Steering      : Knuckle__Upright__Front_Left, Knuckle__Upright__Front_Right

Asset
-----
The ``leatherback.usd`` file is bundled inside the ``leatherback_lidar.robots``
package and resolved automatically via ``importlib.resources``.  No external
path or environment variable is required.
"""

from importlib.resources import files

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

# ---------------------------------------------------------------------------
# Asset path — always resolved from inside the installed package.
# ---------------------------------------------------------------------------
LEATHERBACK_ASSET_PATH: str = str(
    files("leatherback_lidar.robots").joinpath("leatherback.usd")
)

# ---------------------------------------------------------------------------
# Articulation configuration
# ---------------------------------------------------------------------------
LEATHERBACK_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=LEATHERBACK_ASSET_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=100.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.05),
        joint_pos={
            "Wheel__Knuckle__Front_Left": 0.0,
            "Wheel__Knuckle__Front_Right": 0.0,
            "Wheel__Upright__Rear_Right": 0.0,
            "Wheel__Upright__Rear_Left": 0.0,
            "Knuckle__Upright__Front_Right": 0.0,
            "Knuckle__Upright__Front_Left": 0.0,
        },
    ),
    actuators={
        # Velocity-controlled drive wheels (all four)
        "throttle": ImplicitActuatorCfg(
            joint_names_expr=["Wheel.*"],
            effort_limit_sim=40000.0,
            velocity_limit_sim=100.0,
            stiffness=0.0,
            damping=1000.0,
        ),
        # Position-controlled front steering knuckles
        "steering": ImplicitActuatorCfg(
            joint_names_expr=["Knuckle__Upright__Front.*"],
            effort_limit_sim=40000.0,
            velocity_limit_sim=100.0,
            stiffness=1000.0,
            damping=0.0,
        ),
    },
)
