# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the Leatherback LiDAR navigation task."""

# Re-export all standard IsaacLab MDP terms so callers only need to import
# from this module.
from isaaclab.envs.mdp import *  # noqa: F401, F403

# Custom action term
from .actions import AckermannAction, AckermannActionCfg  # noqa: F401

# Custom observation functions
from .observations import (  # noqa: F401
    base_ang_vel_yaw,
    base_lin_vel_2d,
    goal_distance,
    goal_heading_error,
    goal_position_b,
    lidar_ranges,
)

# Online mapping + wave-front path guidance
from .mapper import path_guidance  # noqa: F401

# Custom reward functions
from .rewards import (  # noqa: F401
    compliance_penalty,
    forward_brake_penalty,
    forward_speed_reward,
    goal_approach_brake,
    goal_heading,
    goal_progress,
    goal_reached_bonus,
    obstacle_proximity_penalty,
)

# Custom termination functions (bad_orientation, time_out come from isaaclab.envs.mdp via *)
from .terminations import collision, goal_reached  # noqa: F401
