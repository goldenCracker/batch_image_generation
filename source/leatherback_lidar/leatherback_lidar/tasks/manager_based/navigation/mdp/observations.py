# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation functions for the Leatherback LiDAR navigation task.

Observation layout (total 369 dims)
------------------------------------
  lidar_ranges          360  normalised range per beam in [0, 1]
  goal_position_b         2  goal (x, y) in robot body frame [m]
  goal_distance           1  Euclidean distance to goal [m]
  goal_heading_error      1  angle from robot forward to goal [rad]
  base_lin_vel            2  (vx, vy) in body frame [m/s]
  base_ang_vel            1  yaw rate [rad/s]
  last_action             2  previous [lin_vel_cmd, ang_vel_cmd] in [-1, 1]
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lidar_ranges(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    min_range: float = 0.2,
    max_range: float = 10.0,
) -> torch.Tensor:
    """Normalised LiDAR range scan.

    Each beam distance is mapped to [0, 1]: 0 = far (at max_range), 1 = close
    (at min_range).  Rays that miss all geometry are treated as max_range.

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity cfg pointing to the LiDAR ``RayCaster``.
        min_range: Minimum valid range [m] (clips very close readings).
        max_range: Maximum sensor range [m].

    Returns:
        Tensor (num_envs, num_beams) of normalised range values in [0, 1].
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]

    ray_hits_w = sensor.data.ray_hits_w          # (N, B, 3)
    pos_w = sensor.data.pos_w.unsqueeze(1)        # (N, 1, 3)

    distances = torch.norm(ray_hits_w - pos_w, dim=2)  # (N, B)
    # Replace non-finite values (no hit) with max_range
    distances = torch.where(torch.isfinite(distances), distances, torch.full_like(distances, max_range))
    distances = torch.clamp(distances, min_range, max_range)

    # Normalise: closer → higher value
    return (max_range - distances) / (max_range - min_range)


def goal_position_b(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Goal position expressed in the robot body frame.

    Only the (x, y) components are returned (ground vehicle assumption).

    Args:
        env: The environment instance.
        asset_cfg: Scene entity cfg for the robot articulation.

    Returns:
        Tensor (num_envs, 2) with [x, y] of goal in body frame [m].
    """
    robot: RigidObject = env.scene[asset_cfg.name]
    goal_vec_w = env.goal_pos_w[:, :3] - robot.data.root_pos_w[:, :3]
    goal_vec_b = quat_apply_inverse(yaw_quat(robot.data.root_quat_w), goal_vec_w)
    return goal_vec_b[:, :2]


def goal_distance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Euclidean distance from robot to goal in 2-D.

    Args:
        env: The environment instance.
        asset_cfg: Scene entity cfg for the robot articulation.

    Returns:
        Tensor (num_envs, 1) with distance [m].
    """
    robot: RigidObject = env.scene[asset_cfg.name]
    delta = env.goal_pos_w[:, :2] - robot.data.root_pos_w[:, :2]
    return torch.norm(delta, dim=1, keepdim=True)


def goal_heading_error(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Signed angle from the robot's forward axis to the goal direction [rad].

    Positive → goal is to the left; negative → goal is to the right.

    Args:
        env: The environment instance.
        asset_cfg: Scene entity cfg for the robot articulation.

    Returns:
        Tensor (num_envs, 1) with heading error in [-π, π].
    """
    g_b = goal_position_b(env, asset_cfg)
    return torch.atan2(g_b[:, 1], g_b[:, 0]).unsqueeze(1)


def base_lin_vel_2d(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Robot base linear velocity (vx, vy) in the body frame.

    Args:
        env: The environment instance.
        asset_cfg: Scene entity cfg for the robot articulation.

    Returns:
        Tensor (num_envs, 2) [m/s].
    """
    robot: RigidObject = env.scene[asset_cfg.name]
    return robot.data.root_lin_vel_b[:, :2]


def base_ang_vel_yaw(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Robot yaw rate (angular velocity around world-z axis).

    Args:
        env: The environment instance.
        asset_cfg: Scene entity cfg for the robot articulation.

    Returns:
        Tensor (num_envs, 1) [rad/s].
    """
    robot: RigidObject = env.scene[asset_cfg.name]
    return robot.data.root_ang_vel_b[:, 2:3]
