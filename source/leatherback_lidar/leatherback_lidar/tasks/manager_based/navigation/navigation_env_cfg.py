# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Leatherback LiDAR obstacle-field navigation environment configuration.

Architecture overview
---------------------
A single end-to-end PPO policy receives:
  - 360-beam LiDAR scan (normalised distances)
  - Goal position in body frame, distance, and heading error
  - Robot linear and angular velocities
  - Previous action

And outputs [linear_velocity, angular_velocity] in [-1, 1], which the
``AckermannAction`` term converts to wheel velocity and steering targets.

Obstacle field — "maze-like but not just maze"
----------------------------------------------
Each environment contains up to ``N_MAX_OBSTACLES`` kinematic wall segments
repositioned randomly at every episode reset.  At low counts they produce an
open obstacle course; at high counts their random orientations overlap to form
organic corridors that require genuine path-finding.  Unlike a strict grid maze:
  - No pre-computation or BFS needed at reset time
  - Obstacle placement is fully vectorised on GPU
  - The policy cannot exploit a regular grid structure

Difficulty curriculum
---------------------
A rolling 200-episode success buffer drives a global ``maze_level`` counter
(0–3).  When the success rate exceeds 0.70 the level is advanced: more
obstacles become active and the goal is placed farther away.

LiDAR
-----
``MultiMeshRayCasterCfg`` provides a 360° horizontal scan (1° resolution,
10 m range) tracking both the static ground plane and all per-env kinematic
obstacle meshes.
"""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.patterns import patterns_cfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from leatherback_lidar.robots import LEATHERBACK_CFG
from leatherback_lidar.tasks.manager_based.navigation import maze as _maze

from . import mdp


##
# Scene definition
##


@configclass
class NavSceneCfg(InteractiveSceneCfg):
    """Interactive scene for LiDAR obstacle-field navigation.

    Contains:
      - Flat terrain (plane)
      - Leatherback robot
      - 360-degree LiDAR (MultiMeshRayCaster on chassis)
      - Contact sensor for collision detection
      - 24 kinematic obstacle wall segments (declared as explicit fields)
      - Dome sky light

    The 24 obstacle slots are declared as explicit @configclass fields.
    This is required because IsaacLab's InteractiveScene discovers entities
    via ``dataclasses.fields()`` — only declared fields are seen.
    Dynamically-added attributes (via setattr in __post_init__) are NOT
    picked up, so they must be hard-coded here.
    """

    # ------------------------------------------------------------------
    # Terrain — flat infinite ground plane
    # ------------------------------------------------------------------
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        max_init_terrain_level=None,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # ------------------------------------------------------------------
    # Robot
    # ------------------------------------------------------------------
    robot: ArticulationCfg = LEATHERBACK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # ------------------------------------------------------------------
    # 360-degree LiDAR sensor
    # ------------------------------------------------------------------
    lidar: MultiMeshRayCasterCfg = MultiMeshRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Rigid_Bodies/Chassis",
        offset=MultiMeshRayCasterCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.18),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        update_period=0.0,
        max_distance=10.0,
        ray_alignment="yaw",
        mesh_prim_paths=[
            "/World/ground",
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Obstacle_.*",
                track_mesh_transforms=True,
                is_shared=False,
            ),
        ],
        pattern_cfg=patterns_cfg.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=1.0,
        ),
        debug_vis=False,
    )

    # ------------------------------------------------------------------
    # Contact sensor
    # ------------------------------------------------------------------
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Rigid_Bodies/.*",
        history_length=2,
        track_air_time=False,
        debug_vis=False,
    )

    # ------------------------------------------------------------------
    # Kinematic obstacle wall segments (24 slots, all explicit fields)
    # ------------------------------------------------------------------
    obstacle_0:  RigidObjectCfg = _maze.OBSTACLE_CFGS[0]
    obstacle_1:  RigidObjectCfg = _maze.OBSTACLE_CFGS[1]
    obstacle_2:  RigidObjectCfg = _maze.OBSTACLE_CFGS[2]
    obstacle_3:  RigidObjectCfg = _maze.OBSTACLE_CFGS[3]
    obstacle_4:  RigidObjectCfg = _maze.OBSTACLE_CFGS[4]
    obstacle_5:  RigidObjectCfg = _maze.OBSTACLE_CFGS[5]
    obstacle_6:  RigidObjectCfg = _maze.OBSTACLE_CFGS[6]
    obstacle_7:  RigidObjectCfg = _maze.OBSTACLE_CFGS[7]
    obstacle_8:  RigidObjectCfg = _maze.OBSTACLE_CFGS[8]
    obstacle_9:  RigidObjectCfg = _maze.OBSTACLE_CFGS[9]
    obstacle_10: RigidObjectCfg = _maze.OBSTACLE_CFGS[10]
    obstacle_11: RigidObjectCfg = _maze.OBSTACLE_CFGS[11]
    obstacle_12: RigidObjectCfg = _maze.OBSTACLE_CFGS[12]
    obstacle_13: RigidObjectCfg = _maze.OBSTACLE_CFGS[13]
    obstacle_14: RigidObjectCfg = _maze.OBSTACLE_CFGS[14]
    obstacle_15: RigidObjectCfg = _maze.OBSTACLE_CFGS[15]
    obstacle_16: RigidObjectCfg = _maze.OBSTACLE_CFGS[16]
    obstacle_17: RigidObjectCfg = _maze.OBSTACLE_CFGS[17]
    obstacle_18: RigidObjectCfg = _maze.OBSTACLE_CFGS[18]
    obstacle_19: RigidObjectCfg = _maze.OBSTACLE_CFGS[19]
    obstacle_20: RigidObjectCfg = _maze.OBSTACLE_CFGS[20]
    obstacle_21: RigidObjectCfg = _maze.OBSTACLE_CFGS[21]
    obstacle_22: RigidObjectCfg = _maze.OBSTACLE_CFGS[22]
    obstacle_23: RigidObjectCfg = _maze.OBSTACLE_CFGS[23]

    # ------------------------------------------------------------------
    # Lighting
    # ------------------------------------------------------------------
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# MDP component configurations
##


@configclass
class ActionsCfg:
    """Action space: normalised [lin_vel, ang_vel] → Ackermann drive."""

    drive: mdp.AckermannActionCfg = mdp.AckermannActionCfg(
        asset_name="robot",
        max_lin_vel=3.0,
        max_ang_vel=3.0,
        wheel_radius=0.085,
        wheelbase=0.35,
        max_steer_angle=0.55,
        v_min_for_steering=0.05,
        smoothing_alpha=0.6,
    )


@configclass
class ObservationsCfg:
    """Observation space (total 369 dims)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Policy observation group.

        Observation vector layout:
          [0:360]   lidar_ranges       — 360 normalised beam distances
          [360:362] goal_position_b    — goal (x, y) in body frame
          [362:363] goal_distance      — distance to goal
          [363:364] goal_heading_error — heading error to goal
          [364:366] base_lin_vel       — (vx, vy) in body frame
          [366:367] base_ang_vel       — yaw rate
          [367:369] last_action        — previous [lin_vel_cmd, ang_vel_cmd]
        """

        lidar = ObsTerm(
            func=mdp.lidar_ranges,
            params={
                "sensor_cfg": SceneEntityCfg("lidar"),
                "min_range": 0.2,
                "max_range": 10.0,
            },
        )

        goal_pos = ObsTerm(
            func=mdp.goal_position_b,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        goal_dist = ObsTerm(
            func=mdp.goal_distance,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        goal_heading = ObsTerm(
            func=mdp.goal_heading_error,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        lin_vel = ObsTerm(
            func=mdp.base_lin_vel_2d,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        ang_vel = ObsTerm(
            func=mdp.base_ang_vel_yaw,
            params={"asset_cfg": SceneEntityCfg("robot")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Events that run at episode reset."""

    reset_robot = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {
                "x": (-0.4, 0.4),
                "y": (-0.4, 0.4),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (0.9, 1.1),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms.

    Weight magnitudes:
    - Successful episode: ~+100 cumulative (bonus 50 + progress ~50)
    - Collision episode: ~-100 (clearly worse than any failed navigation)
    - Timeout: ~-4.5 (mild, discourages wandering)
    """

    # Dense distance-reduction signal (+10/m closer, -15/m farther)
    goal_progress = RewTerm(
        func=mdp.goal_progress,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # Soft heading alignment bonus
    goal_heading = RewTerm(
        func=mdp.goal_heading,
        weight=0.02,
        params={"std": 0.5, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Sparse success bonus
    goal_reached = RewTerm(
        func=mdp.goal_reached_bonus,
        weight=50.0,
        params={"threshold": 0.3, "bonus": 1.0, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Failure penalty (collision or bad orientation only, not timeout/success)
    termination_penalty = RewTerm(
        func=mdp.is_terminated_term,
        weight=-100.0,
        params={"term_keys": ["collision", "bad_orientation"]},
    )

    # Per-step time penalty
    time_penalty = RewTerm(
        func=mdp.is_alive,
        weight=-0.01,
    )

    # Smooth control penalty
    action_rate = RewTerm(
        func=mdp.action_rate_l2,
        weight=-0.001,
    )

    # LiDAR proximity penalty — danger_range=0.5 m so it activates only
    # close to an obstacle, not during normal obstacle-field traversal.
    proximity_penalty = RewTerm(
        func=mdp.obstacle_proximity_penalty,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("lidar"),
            "danger_range": 0.5,
            "max_range": 10.0,
            "min_range": 0.2,
        },
    )


@configclass
class TerminationsCfg:
    """Termination conditions."""

    goal_reached = DoneTerm(
        func=mdp.goal_reached,
        params={"threshold": 0.3, "asset_cfg": SceneEntityCfg("robot")},
        time_out=True,
    )

    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.5, "asset_cfg": SceneEntityCfg("robot")},
    )

    collision = DoneTerm(
        func=mdp.collision,
        params={
            "threshold": 1.0,
            "min_horizontal_ratio": 0.3,
            "sensor_cfg": SceneEntityCfg("contact_sensor"),
        },
    )

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


##
# Visualisation markers
##


_GOAL_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/GoalMarker",
    markers={
        "sphere": sim_utils.SphereCfg(
            radius=0.15,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
        ),
    },
)

_LIDAR_BEAM_MARKER_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/LidarBeams",
    markers={
        "clear": sim_utils.SphereCfg(
            radius=0.04,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.8, 1.0)),
        ),
        "danger": sim_utils.SphereCfg(
            radius=0.04,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.3, 0.0)),
        ),
    },
)


##
# Custom environment class
##


class LeatherbackNavEnv(ManagerBasedRLEnv):
    """Leatherback LiDAR obstacle-field navigation environment.

    Extends ``ManagerBasedRLEnv`` with:
    - Per-episode randomised obstacle placement (vectorised on GPU)
    - Per-episode goal resampling with obstacle clearance
    - Rolling success-rate curriculum (4 difficulty levels)
    """

    cfg: "LeatherbackNavEnvCfg"

    # Rolling success buffer size (number of episodes)
    _SUCCESS_BUFFER_SIZE: int = 200
    # Success rate needed to advance one difficulty level
    _ADVANCE_THRESHOLD: float = 0.70

    def __init__(self, cfg: "LeatherbackNavEnvCfg", render_mode: str | None = None, **kwargs):
        num_envs = cfg.scene.num_envs
        device = cfg.sim.device

        # Goal positions in world frame — initialised before super().__init__()
        self.goal_pos_w = torch.zeros((num_envs, 3), device=device)

        # Flag: which envs just had their goal reset (suppresses spurious reward)
        self._goal_just_reset = torch.zeros(num_envs, dtype=torch.bool, device=device)

        # Current difficulty level (global, shared across all envs)
        self.maze_level: int = 0

        # Rolling success ring-buffer
        self._success_buf = torch.zeros(
            self._SUCCESS_BUFFER_SIZE, dtype=torch.float32, device=device
        )
        self._success_buf_ptr: int = 0
        self._success_buf_count: int = 0   # how many entries are valid

        super().__init__(cfg, render_mode, **kwargs)

        if cfg.debug_vis:
            self._goal_markers = VisualizationMarkers(_GOAL_MARKER_CFG)
            self._lidar_hit_markers = VisualizationMarkers(_LIDAR_BEAM_MARKER_CFG)
            self.sim.add_render_callback("nav_debug_vis", self._debug_vis_callback)

    # ------------------------------------------------------------------
    # Reset entry point
    # ------------------------------------------------------------------

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        """Reset specified environments.

        Order:
        1. Curriculum check (uses outcomes of just-terminated episodes)
        2. Parent reset (robot pose, joints, manager states)
        3. Obstacle placement
        4. Goal resampling
        """
        self._update_curriculum(env_ids)
        super()._reset_idx(env_ids)
        self._apply_obstacles(env_ids)
        self._resample_goals(env_ids)

    # ------------------------------------------------------------------
    # Curriculum
    # ------------------------------------------------------------------

    def _update_curriculum(self, env_ids: torch.Tensor) -> None:
        """Record episode outcomes and advance difficulty if the rolling
        success rate exceeds the threshold.

        A reset is treated as a "success" when the robot is within the goal
        threshold at the moment of reset (i.e. it reached the goal and the
        episode terminated via goal_reached).  All other terminations
        (collision, bad orientation, timeout) count as failures.
        """
        if len(env_ids) == 0:
            return

        robot = self.scene["robot"]
        dist = torch.norm(
            self.goal_pos_w[env_ids, :2] - robot.data.root_pos_w[env_ids, :2],
            dim=1,
        )
        successes = (dist < 0.3).float()   # match goal_reached threshold

        for s in successes:
            self._success_buf[self._success_buf_ptr] = s.item()
            self._success_buf_ptr = (self._success_buf_ptr + 1) % self._SUCCESS_BUFFER_SIZE
            self._success_buf_count = min(self._success_buf_count + 1, self._SUCCESS_BUFFER_SIZE)

        if self._success_buf_count == 0:
            return

        valid = self._success_buf[: self._success_buf_count]
        rate = valid.mean().item()

        if rate >= self._ADVANCE_THRESHOLD and self.maze_level < _maze.N_LEVELS - 1:
            self.maze_level += 1
            # Reset buffer so stale successes don't immediately advance again
            self._success_buf.zero_()
            self._success_buf_ptr = 0
            self._success_buf_count = 0

    # ------------------------------------------------------------------
    # Obstacle placement (vectorised)
    # ------------------------------------------------------------------

    def _apply_obstacles(self, env_ids: torch.Tensor) -> None:
        """Teleport obstacle slots to random positions for the reset envs.

        Active obstacles (0 … n_active-1) are placed at random (x, y, yaw)
        within the level's placement bounds, with a clearance zone around the
        robot spawn point.  Inactive slots (n_active … N_MAX-1) are parked at
        z = PARK_Z.

        All position sampling is done on GPU; one call to
        ``write_root_state_to_sim`` per obstacle slot (vectorised over envs).
        """
        n = len(env_ids)
        if n == 0:
            return

        level_cfg = _maze.LEVELS[self.maze_level]
        n_active = level_cfg["n_active"]
        x_lo, x_hi = level_cfg["x_range"]
        y_lo, y_hi = level_cfg["y_range"]
        clearance = level_cfg["spawn_clearance"]
        device = self.device

        origins = self.scene.env_origins[env_ids]  # (n, 3)

        for slot in range(_maze.N_MAX_OBSTACLES):
            obstacle = self.scene[f"obstacle_{slot}"]
            root_state = obstacle.data.default_root_state[env_ids].clone()

            if slot < n_active:
                # Sample (x, y) with robot-spawn clearance, vectorised
                x_local = self._sample_excluding_zero(n, (x_lo, x_hi), clearance, device)
                y_local = self._sample_excluding_zero(n, (y_lo, y_hi), clearance, device)
                yaw = torch.rand(n, device=device) * math.pi  # [0, π] (walls symmetric)

                root_state[:, 0] = x_local + origins[:, 0]
                root_state[:, 1] = y_local + origins[:, 1]
                root_state[:, 2] = _maze.OBSTACLE_HALF_H

                # Quaternion from yaw (w, x, y, z)
                half_yaw = yaw * 0.5
                root_state[:, 3] = torch.cos(half_yaw)   # qw
                root_state[:, 4] = 0.0                    # qx
                root_state[:, 5] = 0.0                    # qy
                root_state[:, 6] = torch.sin(half_yaw)   # qz
            else:
                # Park underground — keep default xy, zero velocity
                root_state[:, 2] = _maze.PARK_Z
                root_state[:, 3] = 1.0   # identity quaternion
                root_state[:, 4:7] = 0.0

            root_state[:, 7:] = 0.0   # zero velocities (kinematic, but be explicit)

            obstacle.write_root_state_to_sim(root_state, env_ids=env_ids)

    @staticmethod
    def _sample_excluding_zero(
        n: int,
        bounds: tuple[float, float],
        exclusion_radius: float,
        device: torch.device,
    ) -> torch.Tensor:
        """Sample n values uniformly in [lo, hi] excluding (-r, +r).

        Uses rejection sampling with up to 8 attempts; falls back to the
        boundary region if needed.
        """
        lo, hi = bounds
        result = torch.zeros(n, device=device)
        needs = torch.ones(n, dtype=torch.bool, device=device)

        for _ in range(8):
            if not needs.any():
                break
            cand = torch.rand(n, device=device) * (hi - lo) + lo
            valid = cand.abs() > exclusion_radius
            accept = valid & needs
            result[accept] = cand[accept]
            needs[accept] = False

        # Fallback: snap remaining to the far edge
        if needs.any():
            fallback = torch.where(
                torch.rand(n, device=device) > 0.5,
                torch.full((n,), hi * 0.9, device=device),
                torch.full((n,), lo * 0.9, device=device),
            )
            result[needs] = fallback[needs]

        return result

    # ------------------------------------------------------------------
    # Goal resampling
    # ------------------------------------------------------------------

    def _resample_goals(self, env_ids: torch.Tensor) -> None:
        """Sample a new goal for each env in env_ids.

        Goals are drawn at a random distance and angle from the env origin.
        A goal is rejected if it falls within GOAL_OBS_CLEARANCE of any
        active obstacle centre.  Up to 8 rejection attempts are made; on
        fallback the goal is placed at maximum distance.
        """
        n = len(env_ids)
        if n == 0:
            return

        level_cfg = _maze.LEVELS[self.maze_level]
        n_active = level_cfg["n_active"]
        goal_min = level_cfg["goal_min_dist"]
        goal_max = level_cfg["goal_max_dist"]
        device = self.device

        origins = self.scene.env_origins[env_ids]  # (n, 3)

        # Collect active obstacle world-frame XY: shape (n_active, n, 2)
        obs_pos_list = []
        for slot in range(n_active):
            obs = self.scene[f"obstacle_{slot}"]
            obs_pos_list.append(obs.data.root_pos_w[env_ids, :2])   # (n, 2)
        obs_pos_w = torch.stack(obs_pos_list, dim=1)  # (n, n_active, 2)

        # Initial candidates
        dist = torch.rand(n, device=device) * (goal_max - goal_min) + goal_min
        angle = torch.rand(n, device=device) * 2.0 * math.pi
        x_local = dist * torch.cos(angle)
        y_local = dist * torch.sin(angle)

        needs = torch.ones(n, dtype=torch.bool, device=device)

        for _ in range(8):
            if not needs.any():
                break

            x_w = x_local + origins[:, 0]
            y_w = y_local + origins[:, 1]
            goal_xy = torch.stack([x_w, y_w], dim=1).unsqueeze(1)  # (n, 1, 2)

            too_close = (
                torch.norm(goal_xy - obs_pos_w, dim=2) < _maze.GOAL_OBS_CLEARANCE
            ).any(dim=1)

            accept = (~too_close) & needs
            needs[accept] = False

            if needs.any():
                new_dist = torch.rand(n, device=device) * (goal_max - goal_min) + goal_min
                new_angle = torch.rand(n, device=device) * 2.0 * math.pi
                x_local = torch.where(needs, new_dist * torch.cos(new_angle), x_local)
                y_local = torch.where(needs, new_dist * torch.sin(new_angle), y_local)

        # Fallback for any remaining
        if needs.any():
            fb_angle = torch.rand(n, device=device) * 2.0 * math.pi
            x_local = torch.where(needs, goal_max * torch.cos(fb_angle), x_local)
            y_local = torch.where(needs, goal_max * torch.sin(fb_angle), y_local)

        self.goal_pos_w[env_ids, 0] = x_local + origins[:, 0]
        self.goal_pos_w[env_ids, 1] = y_local + origins[:, 1]
        self.goal_pos_w[env_ids, 2] = 0.0

        self._goal_just_reset[env_ids] = True

    # ------------------------------------------------------------------
    # Debug visualisation
    # ------------------------------------------------------------------

    def _debug_vis_callback(self, event) -> None:
        """Render goal sphere markers and LiDAR beam hit points."""
        if not hasattr(self, "_goal_markers"):
            return

        goal_vis = self.goal_pos_w.clone()
        goal_vis[:, 2] = 0.15
        self._goal_markers.visualize(translations=goal_vis)

        if not hasattr(self, "_lidar_hit_markers"):
            return

        vis_env = self.cfg.viewer.env_index
        sensor = self.scene.sensors["lidar"]
        ray_hits = sensor.data.ray_hits_w[vis_env]
        pos_w = sensor.data.pos_w[vis_env]

        vec = ray_hits - pos_w.unsqueeze(0)
        dists = torch.norm(vec, dim=-1)

        valid = torch.isfinite(dists) & (dists < 9.9)
        if not valid.any():
            return

        valid_hits = ray_hits[valid].clone()
        valid_dists = dists[valid]
        valid_hits[:, 2] = valid_hits[:, 2].clamp(min=0.02)

        danger_range: float = 0.5
        marker_indices = torch.where(
            valid_dists < danger_range,
            torch.ones(valid.sum(), dtype=torch.long, device=self.device),
            torch.zeros(valid.sum(), dtype=torch.long, device=self.device),
        )
        self._lidar_hit_markers.visualize(
            translations=valid_hits,
            marker_indices=marker_indices,
        )


##
# Environment configurations
##


@configclass
class LeatherbackNavEnvCfg(ManagerBasedRLEnvCfg):
    """Training configuration for the Leatherback LiDAR obstacle-field navigation task."""

    class_type = LeatherbackNavEnv

    scene: NavSceneCfg = NavSceneCfg(num_envs=512, env_spacing=20.0)

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    viewer: ViewerCfg = ViewerCfg(
        eye=(12.0, 12.0, 8.0),
        origin_type="world",
        env_index=0,
        asset_name="robot",
    )

    debug_vis: bool = False

    def __post_init__(self):
        self.decimation = 4               # policy at 15 Hz (60 Hz physics)
        self.episode_length_s = 30.0

        self.sim.dt = 1.0 / 60.0
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material


@configclass
class LeatherbackNavEnvCfg_PLAY(LeatherbackNavEnvCfg):
    """Evaluation configuration — hardest level, fewer envs, noise off."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 25.0
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 30.0
        self.debug_vis = False
        # Set env.maze_level = N_LEVELS - 1 in the play script to force hardest level.
