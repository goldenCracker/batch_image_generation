# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom termination functions for the Leatherback LiDAR navigation task.

Custom conditions (standard ones come from isaaclab.envs.mdp)
--------------------------------------------------------------
  goal_reached : success — robot is within threshold of goal
  collision    : failure — contact force with significant horizontal
                 component detected (obstacle hit, not ground roll)

Standard conditions re-used from isaaclab.envs.mdp (via mdp/__init__.py *)
---------------------------------------------------------------------------
  bad_orientation : robot tilted beyond limit_angle
  time_out        : episode length exceeded
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def goal_reached(
    env: ManagerBasedRLEnv,
    threshold: float = 0.3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate (success) when the robot reaches the goal.

    Args:
        env: The environment instance.
        threshold: Success radius [m].
        asset_cfg: Scene entity cfg for the robot.

    Returns:
        Boolean tensor (num_envs,); True → terminate.
    """
    robot: RigidObject = env.scene[asset_cfg.name]
    delta = env.goal_pos_w[:, :2] - robot.data.root_pos_w[:, :2]
    # success-radius curriculum: env may shrink ``_goal_thresh`` from a large
    # value down to ``threshold`` during training (eval keeps it at threshold).
    thresh = getattr(env, "_goal_thresh", threshold)
    return torch.norm(delta, dim=1) < thresh


def collision(
    env: ManagerBasedRLEnv,
    threshold: float = 1.0,
    min_horizontal_ratio: float = 0.3,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_sensor"),
) -> torch.Tensor:
    """Terminate on collision with an obstacle.

    Normal wheel–ground contact (primarily vertical force) is ignored by
    requiring that the horizontal component of the contact force exceeds
    ``min_horizontal_ratio`` of the total force magnitude.  Only forces
    above ``threshold`` [N] that pass this filter trigger termination.

    Args:
        env: The environment instance.
        threshold: Horizontal force threshold for collision detection [N].
        min_horizontal_ratio: Minimum fraction of force that must be horizontal.
        sensor_cfg: Scene entity cfg for the contact sensor.

    Returns:
        Boolean tensor (num_envs,); True → terminate.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    forces = sensor.data.net_forces_w          # (N, num_bodies, 3)
    h_mag = torch.norm(forces[..., :2], dim=-1)  # horizontal magnitude
    t_mag = torch.norm(forces, dim=-1)           # total magnitude

    h_ratio = torch.where(t_mag > 1e-6, h_mag / t_mag, torch.zeros_like(t_mag))

    # Only consider forces with significant horizontal component
    collision_forces = torch.where(h_ratio > min_horizontal_ratio, t_mag, torch.zeros_like(t_mag))

    max_force = collision_forces.max(dim=1)[0]  # (N,)
    return max_force > threshold


