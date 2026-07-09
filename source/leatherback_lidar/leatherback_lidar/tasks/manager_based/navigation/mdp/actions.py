# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ackermann action term for the Leatherback robot.

Maps normalised [linear_velocity, angular_velocity] commands from the
high-level RL policy directly to wheel velocity targets and front-steering
position targets using the bicycle kinematic model.

Action space (dim = 2)
----------------------
  action[0] : normalised linear velocity  in [-1, 1]
               → actual v [m/s] = action[0] * max_lin_vel
  action[1] : normalised angular velocity in [-1, 1]
               → actual ω [rad/s] = action[1] * max_ang_vel

Conversion (bicycle model)
--------------------------
  wheel ω  = v / wheel_radius   (same for all four driven wheels)
  δ_steer  = atan(ω * wheelbase / max(|v|, v_min))
              (sign flips when reversing; clamped to ±max_steer_angle)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class AckermannAction(ActionTerm):
    """Direct Ackermann velocity command action term.

    The RL policy outputs normalised [lin_vel, ang_vel] commands.
    This term converts them to:
    - Velocity targets for all four driven wheels.
    - Position targets for the two front steering knuckles.

    An optional exponential-moving-average smoother reduces jerkiness.
    """

    cfg: AckermannActionCfg

    def __init__(self, cfg: AckermannActionCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]

        # Cache joint index lists — resolved once after articulation is ready.
        self._wheel_ids: list[int] = self.robot.find_joints("Wheel.*")[0]
        self._steer_ids: list[int] = self.robot.find_joints("Knuckle__Upright__Front.*")[0]

        # Raw policy output (before smoothing), shape (num_envs, 2)
        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)

        # Smoothed commands for continuity, shape (num_envs, 2)
        self._smoothed = torch.zeros(self.num_envs, self.action_dim, device=self.device)

    # ------------------------------------------------------------------
    # ActionTerm interface
    # ------------------------------------------------------------------

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Smoothed [lin_vel (m/s), ang_vel (rad/s)] commands."""
        return self._smoothed

    def process_actions(self, actions: torch.Tensor) -> None:
        """Store raw policy output and apply optional EMA smoothing.

        Args:
            actions: Tensor (num_envs, 2) with values in [-1, 1].
        """
        self._raw_actions[:] = actions

        # Clamp the (unbounded Gaussian-mean) policy output to [-1, 1] BEFORE
        # scaling, so the commanded velocity can never exceed max_lin_vel /
        # max_ang_vel. Without this the policy drives past the scorer's speed
        # (3.0 m/s) and yaw (2.0 rad/s) compliance limits, zeroing those terms.
        a = torch.clamp(actions, -1.0, 1.0)
        v_cmd = a[:, 0] * self.cfg.max_lin_vel
        w_cmd = a[:, 1] * self.cfg.max_ang_vel

        # EMA smoothing (alpha=1.0 → no smoothing)
        alpha = self.cfg.smoothing_alpha
        self._smoothed[:, 0] = alpha * v_cmd + (1.0 - alpha) * self._smoothed[:, 0]
        self._smoothed[:, 1] = alpha * w_cmd + (1.0 - alpha) * self._smoothed[:, 1]

    def apply_actions(self) -> None:
        """Convert smoothed velocity commands to joint targets and write to sim."""
        v = self._smoothed[:, 0]   # linear velocity [m/s]
        w = self._smoothed[:, 1]   # angular velocity [rad/s]

        # --- Wheel velocity targets (rad/s) ---
        wheel_omega = v / self.cfg.wheel_radius  # shape (num_envs,)
        # Broadcast to (num_envs, num_wheels)
        wheel_targets = wheel_omega.unsqueeze(1).expand(-1, len(self._wheel_ids))

        # --- Steering angle (bicycle model) ---
        # δ = atan(ω * L / v),  with |v| clamped to avoid division by zero
        v_abs_safe = torch.clamp(torch.abs(v), min=self.cfg.v_min_for_steering)
        delta_raw = torch.atan(w * self.cfg.wheelbase / v_abs_safe)
        # Flip steering direction when reversing
        delta = torch.where(v >= 0.0, delta_raw, -delta_raw)
        delta = torch.clamp(delta, -self.cfg.max_steer_angle, self.cfg.max_steer_angle)

        # Steering targets relative to default joint position
        default_steer = self.robot.data.default_joint_pos[:, self._steer_ids]
        steer_targets = default_steer + delta.unsqueeze(1).expand(-1, len(self._steer_ids))

        # Write to simulator
        self.robot.set_joint_velocity_target(wheel_targets, joint_ids=self._wheel_ids)
        self.robot.set_joint_position_target(steer_targets, joint_ids=self._steer_ids)

    def reset(self, env_ids: torch.Tensor) -> None:
        self._raw_actions[env_ids] = 0.0
        self._smoothed[env_ids] = 0.0


@configclass
class AckermannActionCfg(ActionTermCfg):
    """Configuration for the Ackermann velocity-command action term."""

    class_type: type[ActionTerm] = AckermannAction

    asset_name: str = "robot"
    """Name of the robot articulation in the scene."""

    # --- Velocity limits ---
    max_lin_vel: float = 3.0
    """Maximum linear velocity [m/s].  Policy output +1 → +max_lin_vel."""

    max_ang_vel: float = 3.0
    """Maximum angular velocity [rad/s].  Policy output +1 → +max_ang_vel."""

    # --- Bicycle-model geometry ---
    wheel_radius: float = 0.085
    """Effective wheel rolling radius [m]."""

    wheelbase: float = 0.35
    """Distance between front and rear axles [m]."""

    max_steer_angle: float = 0.55
    """Physical steering joint limit [rad] (~31.5 degrees)."""

    v_min_for_steering: float = 0.05
    """Minimum |v| used as denominator in atan to avoid division by zero [m/s].
    At very low speeds the steering angle saturates to ±max_steer_angle."""

    # --- Smoothing ---
    smoothing_alpha: float = 0.6
    """EMA factor applied to raw commands.  1.0 = no smoothing, 0.1 = heavy."""
