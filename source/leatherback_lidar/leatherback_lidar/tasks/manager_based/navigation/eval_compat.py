# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluation compatibility wrapper for LeatherbackMazeEnv.

Exposes the internal state of ``LeatherbackMazeEnv`` through the interface
expected by the eval-nav framework:

  ``task_completed``      – bool tensor (num_envs,): robot within goal threshold
  ``task_failed``         – bool tensor: collision / bad orientation / timeout
  ``get_locomotion_data`` – per-step scalars: speed_2d, yaw_rate, …
  ``_log_state``          – dict snapshot for StateLogger
  ``_log_metadata``       – episode-level metadata (goal position)
  ``wrap_for_eval``       – factory function used by EnvironmentManager

The wrapper delegates every unknown attribute to the wrapped env via
``__getattr__``, so it is transparent to any code that only uses standard
Gymnasium or IsaacLab APIs.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class EvalCompatEnv:
    """Thin wrapper that surfaces LeatherbackMazeEnv state for eval-nav."""

    # Maze navigation has no legs, so we skip feet-in-contact metrics.

    def __init__(self, env: "ManagerBasedRLEnv"):
        self._env = env

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    @property
    def unwrapped(self):
        return self._env.unwrapped

    # ------------------------------------------------------------------
    # Eval-nav interface: task_completed / task_failed
    # ------------------------------------------------------------------

    @property
    def task_completed(self) -> torch.Tensor:
        """True for each env that reached the goal on the current step.

        We read the latched ``goal_reached`` value from the termination
        manager rather than recomputing the live distance. The termination
        manager evaluates its terms during ``env.step()`` *before* the
        in-step auto-reset teleports the robot back to spawn, and the stored
        value persists until the next ``compute()``. Measuring the live
        ``root_pos_w`` here would instead see the post-reset spawn pose and
        never register the success (dist >> threshold).
        """
        env = self._env.unwrapped

        # Preferred path: latched termination result (pre-reset state).
        try:
            return env.termination_manager.get_term("goal_reached").clone()
        except (AttributeError, KeyError, RuntimeError):
            pass

        # Fallback: live distance check (used only if the term is unavailable).
        goal_pos_w = getattr(env, "goal_pos_w", None)
        if goal_pos_w is None:
            return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        robot = env.scene["robot"]
        delta = goal_pos_w[:, :2] - robot.data.root_pos_w[:, :2]
        dist  = torch.norm(delta, dim=1)

        # Match the termination threshold from TerminationsCfg.goal_reached
        try:
            threshold = env.cfg.terminations.goal_reached.params["threshold"]
        except (AttributeError, KeyError):
            threshold = 0.3

        return dist < threshold

    @property
    def task_failed(self) -> torch.Tensor:
        """True for each env that terminated due to collision or bad orientation."""
        env     = self._env.unwrapped
        failure = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        try:
            tm = env.termination_manager
            for name in ("collision", "bad_orientation"):
                try:
                    failure = failure | tm.get_term(name)
                except (KeyError, AttributeError):
                    pass
        except AttributeError:
            pass
        return failure

    # ------------------------------------------------------------------
    # Robot / scene accessors
    # ------------------------------------------------------------------

    @property
    def robot(self):
        return self._env.unwrapped.scene["robot"]

    @property
    def device(self) -> torch.device:
        return self._env.unwrapped.device

    # ------------------------------------------------------------------
    # Gym interface pass-through
    # ------------------------------------------------------------------

    def reset(self, *args, **kwargs):
        return self._env.reset(*args, **kwargs)

    def step(self, action):
        return self._env.step(action)

    def close(self):
        return self._env.close()

    def render(self, *args, **kwargs):
        if hasattr(self._env, "render"):
            return self._env.render(*args, **kwargs)

    # ------------------------------------------------------------------
    # Locomotion data (consumed by EpisodeRunner for per-step logging)
    # ------------------------------------------------------------------

    def get_locomotion_data(self, env_idx: int | None = None) -> dict[str, float] | None:
        """Return per-step locomotion scalars for env *env_idx*.

        Keys returned (all float):
            speed_2d, lateral_speed, vertical_speed,
            yaw_rate, roll_pitch_rate, terrain_slope
        """
        idx = env_idx if env_idx is not None else 0
        try:
            env   = self._env.unwrapped
            robot = env.scene["robot"]

            lin_vel = robot.data.root_lin_vel_b[idx]   # body frame
            ang_vel = robot.data.root_ang_vel_b[idx]

            speed_2d = float(torch.norm(lin_vel[:2]).cpu().item())

            # Tilt from quaternion (body up-vector z-component)
            quat       = robot.data.root_quat_w[idx]
            w, x, y, z = quat[0], quat[1], quat[2], quat[3]
            body_up_z  = 1.0 - 2.0 * (x * x + y * y)
            tilt_rad   = float(
                torch.acos(torch.clamp(body_up_z, -1.0, 1.0)).cpu().item()
            )

            return {
                "speed_2d":       speed_2d,
                "lateral_speed":  float(torch.abs(lin_vel[1]).cpu().item()),
                "vertical_speed": float(torch.abs(lin_vel[2]).cpu().item()),
                "yaw_rate":       float(torch.abs(ang_vel[2]).cpu().item()),
                "roll_pitch_rate":float(torch.norm(ang_vel[:2]).cpu().item()),
                "terrain_slope":  tilt_rad,
            }
        except Exception:
            return None

    # ------------------------------------------------------------------
    # State logging (consumed by eval-nav StateLogger)
    # ------------------------------------------------------------------

    def _log_state(
        self,
        env_idx: int | None = None,
        info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state: dict[str, Any] = {}
        idx = env_idx if env_idx is not None else 0
        try:
            env   = self._env.unwrapped
            robot = env.scene["robot"]

            pos_w = robot.data.root_pos_w
            state["position"] = (
                pos_w[idx, :3].cpu().numpy() if torch.is_tensor(pos_w) else pos_w[idx, :3]
            )

            quat_w = robot.data.root_quat_w[idx]
            state["quat_w"] = float(quat_w[0].cpu().item())

            state["lin_vel_b"] = robot.data.root_lin_vel_b[idx].cpu().numpy()
            state["ang_vel_b"] = robot.data.root_ang_vel_b[idx].cpu().numpy()

            goal_pos_w = getattr(env, "goal_pos_w", None)
            if goal_pos_w is not None:
                state["goal_pos_w"] = goal_pos_w[idx].cpu().numpy()

            for prop_name in ("task_completed", "task_failed"):
                val = getattr(self, prop_name)
                if torch.is_tensor(val):
                    state[prop_name] = (
                        bool(val[idx].cpu().item()) if val.numel() > 1
                        else bool(val.cpu().item())
                    )
                else:
                    state[prop_name] = bool(val)

            if info:
                for key in ("success", "timeout"):
                    if key in info:
                        v = info[key]
                        if torch.is_tensor(v):
                            state[key] = (
                                float(v[idx].cpu().item()) if v.numel() > 1
                                else float(v.cpu().item())
                            )
                        else:
                            state[key] = v
        except Exception:
            pass
        return state

    def _log_metadata(self, env_idx: int | None = None) -> dict[str, Any] | None:
        idx = env_idx if env_idx is not None else 0
        try:
            env       = self._env.unwrapped
            goal_pos_w = getattr(env, "goal_pos_w", None)
            if goal_pos_w is None:
                return None
            return {"goal_position": goal_pos_w[idx].cpu().numpy()}
        except Exception:
            return None


def wrap_for_eval(env: "ManagerBasedRLEnv") -> EvalCompatEnv:
    """Wrap a LeatherbackMazeEnv (or any ManagerBasedRLEnv) for evaluation."""
    return EvalCompatEnv(env)
