# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward functions for the Leatherback LiDAR navigation task.

Reward structure
----------------
  goal_progress      : dense distance-reduction signal (asymmetric scaling)
  goal_heading       : exponential reward for aligning with goal direction
  goal_reached       : large sparse bonus on success
  action_rate        : L2 penalty on action change to encourage smooth control
  obstacle_proximity : quadratic penalty when LiDAR nearest beam < danger_range
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def goal_progress(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense reward proportional to distance reduction towards the goal.

    Returns a positive value when the robot moved closer and a (larger)
    negative value when it moved further away to discourage detours.

    The first call per episode returns zeros (no stored previous distance).
    After goal/env resets the stored distance is synchronised to the new
    current distance so that no spurious signal is generated.

    Args:
        env: The environment instance.
        asset_cfg: Scene entity cfg for the robot.

    Returns:
        Tensor (num_envs,) with signed progress scaled by 10.0 (closer) /
        15.0 (farther) per metre.
    """
    robot: RigidObject = env.scene[asset_cfg.name]

    delta = env.goal_pos_w[:, :2] - robot.data.root_pos_w[:, :2]
    current_dist = torch.norm(delta, dim=1)

    if not hasattr(env, "_prev_goal_dist"):
        env._prev_goal_dist = current_dist.clone()
        return torch.zeros(env.num_envs, device=env.device)

    # Sync stored distance for envs whose goal just moved
    if hasattr(env, "_goal_just_reset") and env._goal_just_reset.any():
        env._prev_goal_dist[env._goal_just_reset] = current_dist[env._goal_just_reset]
        env._goal_just_reset[:] = False

    progress = env._prev_goal_dist - current_dist
    env._prev_goal_dist = current_dist.clone()

    return torch.where(
        progress >= 0.0,
        progress * 10.0,   # moving closer: +10 per metre
        progress * 3.0,    # moving away:   -3 per metre (gentle). Was -15, which
                           # punished detours 1.5x harder than approach rewards:
                           # fatal in a MAZE, where rounding a wall means moving
                           # temporarily AWAY from the goal. The harsh penalty made
                           # the policy refuse detours -> wander -> timeout (0 goals).
    )


def goal_heading(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Exponential reward for facing the goal direction.

    Peak value of 1.0 when heading error = 0; decays to ~0.14 at π/2 error.

    Args:
        env: The environment instance.
        std: Decay scale for the exponential kernel [rad].
        asset_cfg: Scene entity cfg for the robot.

    Returns:
        Tensor (num_envs,) in (0, 1].
    """
    from .observations import goal_heading_error

    heading_err = goal_heading_error(env, asset_cfg).squeeze(1)
    return torch.exp(-torch.abs(heading_err) / std)


def goal_reached_bonus(
    env: ManagerBasedRLEnv,
    threshold: float = 0.3,
    bonus: float = 1.0,
    speed_bonus: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Sparse bonus awarded when the robot reaches the goal.

    When ``speed_bonus`` > 0, the bonus is increased for FAST successes:
    ``bonus + speed_bonus * (1 - steps/max_steps)``. This rewards finishing
    quickly *only on episodes that actually reach the goal* (a fast-then-crash
    episode earns nothing), so optimizing for speed does not sacrifice success.

    Returns:
        Tensor (num_envs,) with the (possibly speed-scaled) bonus for success.
    """
    robot: RigidObject = env.scene[asset_cfg.name]
    delta = env.goal_pos_w[:, :2] - robot.data.root_pos_w[:, :2]
    dist = torch.norm(delta, dim=1)
    rew = torch.full_like(dist, bonus)
    if speed_bonus > 0.0:
        frac_left = (1.0 - env.episode_length_buf.float() / float(env.max_episode_length)).clamp(0.0, 1.0)
        rew = rew + speed_bonus * frac_left
    thresh = getattr(env, "_goal_thresh", threshold)   # success-radius curriculum
    return torch.where(dist < thresh, rew, torch.zeros_like(dist))


def forward_brake_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    brake_range: float = 2.5,
    min_range: float = 0.2,
    fwd_halfwidth: int = 45,
    max_range: float = 10.0,
) -> torch.Tensor:
    """Penalize forward speed when a wall is ahead (within the forward LiDAR arc,
    +/- ``fwd_halfwidth`` deg), so the policy slows before head-on obstacles while
    staying fast in open corridors. Penalty = forward_speed * closeness_of_wall_ahead.

    Returns (num_envs,) >= 0.
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    ray_hits_w = sensor.data.ray_hits_w                # (N,B,3)
    pos_w = sensor.data.pos_w.unsqueeze(1)             # (N,1,3)
    d = torch.norm(ray_hits_w - pos_w, dim=2)
    d = torch.where(torch.isfinite(d), d, torch.full_like(d, max_range)).clamp(min_range, max_range)
    B = d.shape[1]
    fwd = B - 108 if B >= 360 else B // 2              # forward beam ~252 for 360 beams
    lo = max(0, fwd - fwd_halfwidth); hi = min(B, fwd + fwd_halfwidth + 1)
    fwd_dist = d[:, lo:hi].min(dim=1).values           # nearest wall AHEAD
    closeness = torch.clamp((brake_range - fwd_dist) / (brake_range - min_range), 0.0, 1.0)
    robot: RigidObject = env.scene[asset_cfg.name]
    fwd_speed = robot.data.root_lin_vel_w[:, :2].norm(dim=1).clamp(min=0.0)
    return closeness * fwd_speed                        # high when FAST toward a near wall


def compliance_penalty(
    env: ManagerBasedRLEnv,
    max_speed: float = 2.7,
    max_yaw: float = 1.8,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Quadratic penalty for physical speed above ``max_speed`` or yaw-rate above
    ``max_yaw`` (set below the scorer's hard limits for margin).

    Returns:
        Tensor (num_envs,) >= 0; zero when within both limits.
    """
    robot: RigidObject = env.scene[asset_cfg.name]
    speed = torch.norm(robot.data.root_lin_vel_w[:, :2], dim=1)
    yaw_rate = robot.data.root_ang_vel_w[:, 2].abs()
    sp_pen = torch.clamp(speed - max_speed, min=0.0) ** 2
    yaw_pen = torch.clamp(yaw_rate - max_yaw, min=0.0) ** 2
    return sp_pen + yaw_pen


def forward_speed_reward(
    env: ManagerBasedRLEnv,
    target_speed: float = 2.6,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense reward for forward speed, saturating at ``target_speed`` (set below
    the scorer's speed limit so it never rewards non-compliant speed).

    Returns (num_envs,) in [0, 1].
    """
    robot: RigidObject = env.scene[asset_cfg.name]
    speed = robot.data.root_lin_vel_w[:, :2].norm(dim=1)
    return torch.clamp(speed, min=0.0, max=target_speed) / target_speed


def goal_approach_brake(
    env: ManagerBasedRLEnv,
    brake_dist: float = 1.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize forward SPEED when close to the goal -> precise deceleration into
    the goal instead of overshooting it. Penalty = closeness_to_goal * speed,
    active only within ``brake_dist`` of the goal. Fixes the failure where a
    fast policy blows past a nearby goal and has to loop back (costly on short
    routes). Returns (num_envs,) >= 0.
    """
    robot: RigidObject = env.scene[asset_cfg.name]
    dist = torch.norm(env.goal_pos_w[:, :2] - robot.data.root_pos_w[:, :2], dim=1)
    closeness = torch.clamp((brake_dist - dist) / brake_dist, 0.0, 1.0)
    speed = robot.data.root_lin_vel_w[:, :2].norm(dim=1).clamp(min=0.0)
    return closeness * speed


def obstacle_proximity_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    danger_range: float = 0.5,
    max_range: float = 10.0,
    min_range: float = 0.2,
) -> torch.Tensor:
    """Smooth penalty based on the closest LiDAR beam.

    Uses the single nearest beam distance to drive a gradient that grows as
    the robot approaches any obstacle.  The penalty is quadratic in penetration
    depth: zero outside ``danger_range``, smooth at the boundary, peaks at 1.0
    when the nearest beam is at ``min_range``.

    ``danger_range`` defaults to 0.5 m — tight enough not to penalise normal
    driving through the obstacle field, but wide enough to give a gradient
    before a hard collision.

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity cfg for the LiDAR sensor.
        danger_range: Distance below which the penalty activates [m].
        max_range: Sensor max range (replaces no-hit rays) [m].
        min_range: Sensor min range [m].

    Returns:
        Tensor (num_envs,) — penalty in [0, 1].
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]

    ray_hits_w = sensor.data.ray_hits_w           # (N, B, 3)
    pos_w = sensor.data.pos_w.unsqueeze(1)         # (N, 1, 3)

    distances = torch.norm(ray_hits_w - pos_w, dim=2)  # (N, B)
    distances = torch.where(
        torch.isfinite(distances), distances, torch.full_like(distances, max_range)
    )
    distances = torch.clamp(distances, min_range, max_range)

    nearest = distances.min(dim=1).values  # (N,) — closest obstacle per env

    penetration = torch.clamp(
        (danger_range - nearest) / (danger_range - min_range), min=0.0, max=1.0
    )
    return penetration ** 2
