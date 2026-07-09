# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Leatherback LiDAR deterministic maze-navigation environment.

Architecture overview
---------------------
Unlike the random-obstacle training env, this environment is fully
deterministic and replayable:

* Three open-maze USD files (4×4, 5×5, 7×7) from the ``leatherback-maze-v1``
  bundle are composed into a single composite stage (``benchmark_world.usd``)
  via USD references, tiling the 3 mazes across an 8×8 grid of 64 slots.
* Each maze defines 10 spawn/goal pairs in ``scenario.json``; each tile selects
  one pair via ``pair = (tile // num_mazes) % num_pairs``.
* Each parallel env is assigned one tile: ``tile_id = env_id % num_tiles``.
  Tile ``k`` uses maze ``k % 3``, placed at world origin
  ``(k%8 × 60, k//8 × 60, 0)``.
* At every episode reset the robot is teleported to the deterministic spawn
  pose for its assigned tile — no RNG, fully replayable.

LiDAR
-----
The 360° LiDAR targets the flat ground plane and all ``/World/MazeWorld/Tile_.*/Walls``
prims (static, shared across all envs).  The 10 m range ensures only the local
tile's walls produce hits.

EnvHub integration
------------------
``LeatherbackMazeEnvCfg_Envhub`` and ``LeatherbackMazeEnvCfg_Envhub_PLAY``
accept ``env_id`` / ``scene_id`` kwargs (injected by
``eval_nav.managers.EnvironmentManager``) and load the bundle via
``nepher.load_env``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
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

from . import mdp


##
# Constants (kept in sync with generate_scenario.py)
##

_TILE_PITCH: float = 60.0
_TILE_COLS:  int   = 8
_GOAL_THRESHOLD: float = 0.3
_ROBOT_Z: float = 0.05


##
# Scene configuration
##


@configclass
class MazeNavSceneCfg(InteractiveSceneCfg):
    """Scene config for maze navigation.

    The composite maze world (benchmark_world.usd) is loaded as a shared
    static asset at ``/World/MazeWorld``; its USD path is filled in by
    ``_build_maze_scene``.  All other scene entities are identical to the
    training config but with no cuboid obstacle slots.
    """

    # ------------------------------------------------------------------
    # Terrain — flat ground plane for robot locomotion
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
    # Composite maze world (USD path set by _build_maze_scene)
    # ------------------------------------------------------------------
    maze_world: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/MazeWorld",
        spawn=sim_utils.UsdFileCfg(usd_path=""),  # replaced by _build_maze_scene
    )

    # ------------------------------------------------------------------
    # Robot
    # ------------------------------------------------------------------
    robot: ArticulationCfg = LEATHERBACK_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # ------------------------------------------------------------------
    # 360° LiDAR — static maze walls, no per-env obstacle tracking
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
                # Target the whole MazeWorld root (1 prim) so IsaacLab's
                # MultiMeshRayCaster treats it as a global shared mesh rather
                # than trying to partition tiles across envs.  All 64 tile
                # wall meshes are merged into one warp mesh at startup; the
                # 10 m max_distance ensures only the local tile produces hits.
                prim_expr="/World/MazeWorld",
                track_mesh_transforms=False,  # walls are fully static
                is_shared=True,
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
    # Lighting
    # ------------------------------------------------------------------
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


def _build_maze_scene(world_usd: str, num_envs: int) -> MazeNavSceneCfg:
    """Create a MazeNavSceneCfg with the composite world USD path set."""
    maze_world_cfg = AssetBaseCfg(
        prim_path="/World/MazeWorld",
        spawn=sim_utils.UsdFileCfg(usd_path=world_usd),
    )
    SceneCls = configclass(
        type(
            "MazeNavSceneWithWorldCfg",
            (MazeNavSceneCfg,),
            {
                "__annotations__": {"maze_world": AssetBaseCfg},
                "maze_world": maze_world_cfg,
            },
        )
    )
    return SceneCls(num_envs=num_envs, env_spacing=_TILE_PITCH)


##
# MDP components (identical to the training env unless noted)
##


@configclass
class ActionsCfg:
    """[lin_vel, ang_vel] → Ackermann drive; max speed 3 m/s."""

    drive: mdp.AckermannActionCfg = mdp.AckermannActionCfg(
        asset_name="robot",
        # Linear velocity cap [m/s], kept below the 3.0 scorer limit for margin.
        max_lin_vel=1.68,
        # Angular velocity cap [rad/s], kept below the 2.0 yaw-rate scorer limit.
        max_ang_vel=1.5,
        # Wheel rolling radius [m].
        wheel_radius=0.0507,
        wheelbase=0.35,
        max_steer_angle=0.55,
        v_min_for_steering=0.05,
        smoothing_alpha=0.6,
    )


@configclass
class ObservationsCfg:
    """369-dim policy observation (identical layout to training env)."""

    @configclass
    class PolicyCfg(ObsGroup):
        lidar = ObsTerm(
            func=mdp.lidar_ranges,
            params={
                "sensor_cfg": SceneEntityCfg("lidar"),
                "min_range": 0.2,
                "max_range": 10.0,
            },
        )
        goal_pos     = ObsTerm(func=mdp.goal_position_b,  params={"asset_cfg": SceneEntityCfg("robot")})
        goal_dist    = ObsTerm(func=mdp.goal_distance,     params={"asset_cfg": SceneEntityCfg("robot")})
        goal_heading = ObsTerm(func=mdp.goal_heading_error,params={"asset_cfg": SceneEntityCfg("robot")})
        lin_vel      = ObsTerm(func=mdp.base_lin_vel_2d,   params={"asset_cfg": SceneEntityCfg("robot")},
                               noise=Unoise(n_min=-0.05, n_max=0.05))
        ang_vel      = ObsTerm(func=mdp.base_ang_vel_yaw,  params={"asset_cfg": SceneEntityCfg("robot")},
                               noise=Unoise(n_min=-0.05, n_max=0.05))
        last_action  = ObsTerm(func=mdp.last_action)
        # Online occupancy mapping + wave-front path guidance (6 dims).
        path_guide   = ObsTerm(
            func=mdp.path_guidance,
            params={"sensor_cfg": SceneEntityCfg("lidar"), "asset_cfg": SceneEntityCfg("robot")},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


##
# MDP event: deterministic robot spawn (defined before EventCfg uses it)
##


def _reset_robot_to_scenario(
    env: "LeatherbackMazeEnv",
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Teleport robots to their scenario-assigned spawn pose.

    No RNG — every env_id maps deterministically to its tile's spawn
    position and yaw via ``tile_id = env_id % num_tiles``.
    """
    robot = env.scene[asset_cfg.name]
    tile_idx = env._env_tile[env_ids.long()]

    spawn_pos_w = env._tile_origins[tile_idx] + env._spawn_local[tile_idx]  # (n, 3)
    spawn_yaw   = env._spawn_yaw[tile_idx]                                   # (n,)

    root_state          = robot.data.default_root_state[env_ids].clone()
    root_state[:, :3]   = spawn_pos_w
    half_yaw            = spawn_yaw * 0.5
    root_state[:, 3]    = torch.cos(half_yaw)   # qw
    root_state[:, 4]    = 0.0                    # qx
    root_state[:, 5]    = 0.0                    # qy
    root_state[:, 6]    = torch.sin(half_yaw)    # qz
    root_state[:, 7:]   = 0.0                    # zero velocities

    robot.write_root_state_to_sim(root_state, env_ids=env_ids)


@configclass
class EventCfg:
    """Deterministic reset from scenario — no RNG for robot pose."""

    reset_robot = EventTerm(
        func=_reset_robot_to_scenario,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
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
    goal_progress = RewTerm(
        func=mdp.goal_progress,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    goal_heading = RewTerm(
        func=mdp.goal_heading,
        weight=0.02,
        params={"std": 0.5, "asset_cfg": SceneEntityCfg("robot")},
    )
    goal_reached = RewTerm(
        func=mdp.goal_reached_bonus,
        weight=50.0,
        params={"threshold": _GOAL_THRESHOLD, "bonus": 1.0, "speed_bonus": 2.6, "asset_cfg": SceneEntityCfg("robot")},
    )
    # Terminal penalty for collision / bad orientation. Kept moderate so that
    # reaching the goal (+50) clearly outweighs the risk of moving through the maze.
    termination_penalty = RewTerm(
        func=mdp.is_terminated_term,
        weight=-22.0,
        params={"term_keys": ["collision", "bad_orientation"]},
    )
    # Gentle per-step cost (matches the Nav env reward): finishing sooner pays
    # off, so the policy is rewarded for faster goal-reaching without trading
    # away success (goal_reached +50 still dominates).
    time_penalty = RewTerm(func=mdp.is_alive, weight=-0.01)
    action_rate  = RewTerm(func=mdp.action_rate_l2, weight=-0.001)
    # Proximity shaping: a moderate penalty within ~0.6 m of a wall encourages
    # corridor-centred driving while still leaving room to turn.
    proximity_penalty = RewTerm(
        func=mdp.obstacle_proximity_penalty,
        weight=-4.0,
        params={
            "sensor_cfg":   SceneEntityCfg("lidar"),
            "danger_range": 0.8,
            "max_range":    10.0,
            "min_range":    0.2,
        },
    )
    # Anticipatory braking: penalize forward speed when a wall is ahead so the
    # policy slows into turns.
    forward_brake = RewTerm(
        func=mdp.forward_brake_penalty,
        weight=-1.2,
        params={"sensor_cfg": SceneEntityCfg("lidar"), "asset_cfg": SceneEntityCfg("robot"),
                "brake_range": 1.5, "fwd_halfwidth": 35},
    )
    # Dense reward for forward speed (saturates below the scorer's speed limit).
    forward_speed = RewTerm(
        func=mdp.forward_speed_reward,
        weight=0.0,
        params={"target_speed": 2.5, "asset_cfg": SceneEntityCfg("robot")},
    )
    # Decelerate into the goal (precise stop, no overshoot on short routes).
    goal_approach_brake = RewTerm(
        func=mdp.goal_approach_brake,
        weight=0.0,
        params={"brake_dist": 1.5, "asset_cfg": SceneEntityCfg("robot")},
    )
    # Penalize physical speed / yaw-rate near the scorer's compliance limits.
    compliance_penalty = RewTerm(
        func=mdp.compliance_penalty,
        weight=-20.0,
        params={"max_speed": 2.85, "max_yaw": 1.1, "asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    goal_reached = DoneTerm(
        func=mdp.goal_reached,
        params={"threshold": _GOAL_THRESHOLD, "asset_cfg": SceneEntityCfg("robot")},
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


class LeatherbackMazeEnv(ManagerBasedRLEnv):
    """Leatherback LiDAR deterministic maze-navigation environment.

    Each of ``num_envs`` parallel environments is permanently assigned to one
    tile in the composite ``benchmark_world.usd``.  Robot spawn pose and goal
    are loaded from ``scenario.json`` — no randomness, full replay.

    ``goal_pos_w`` is a tensor ``(num_envs, 3)`` exposed so that the shared
    ``mdp.goal_reached`` / ``mdp.goal_progress`` / ``mdp.goal_position_b``
    functions work without modification.
    """

    cfg: "LeatherbackMazeEnvCfg"

    def __init__(self, cfg: "LeatherbackMazeEnvCfg", render_mode: str | None = None, **kwargs):
        # Load scenario data before super().__init__ so that the reset event
        # _reset_robot_to_scenario can access _tile_origins / _spawn_local during
        # the first reset triggered inside ManagerBasedRLEnv.__init__.
        self._load_scenario(cfg)

        num_envs = cfg.scene.num_envs
        device   = cfg.sim.device

        self.goal_pos_w       = torch.zeros((num_envs, 3), device=device)
        self._goal_just_reset = torch.zeros(num_envs, dtype=torch.bool, device=device)
        # Goal-reached flag captured at reset time (see _reset_idx / eval_compat).
        self._succeeded       = torch.zeros(num_envs, dtype=torch.bool, device=device)
        # Success-radius curriculum: goal threshold starts large (easy: just get
        # NEAR the goal -> escapes the from-scratch cold-start) and shrinks toward
        # _GOAL_THRESHOLD as the rolling success rate clears 70%. Eval keeps it at
        # _GOAL_THRESHOLD (goal_thresh_start defaults to it).
        self._goal_thresh = float(getattr(cfg, "goal_thresh_start", _GOAL_THRESHOLD))
        self._succ_n = 0; self._succ_k = 0   # rolling reset/success counters (curriculum)

        # Per-env tile assignment (MUST be set before super().__init__, since the
        # reset it triggers uses it). Default = env_id % num_tiles (uniform; used
        # at eval). For TRAINING only, env vars TRAP_TILES (comma list) + TRAP_FRAC
        # remap a fraction of envs to over-represent specific hard tiles so they
        # get far more gradient. Eval never sets TRAP_TILES -> stays uniform.
        env_tile = torch.arange(num_envs, device=device) % self._num_tiles
        _trap_env = os.environ.get("TRAP_TILES", "")
        if _trap_env:
            traps = torch.tensor([int(x) for x in _trap_env.split(",")], device=device)
            frac = float(os.environ.get("TRAP_FRAC", "0.5"))
            n_uw = int(num_envs * frac)
            if n_uw > 0 and len(traps) > 0:
                sel = traps[torch.arange(n_uw, device=device) % len(traps)]
                env_tile[num_envs - n_uw:] = sel
                print(f"[trap-upweight] {n_uw}/{num_envs} envs -> tiles {traps.tolist()}", flush=True)
        self._env_tile = env_tile

        super().__init__(cfg, render_mode, **kwargs)

        # Anchor env_origins to the (possibly upweighted) per-env tile positions.
        self.scene.env_origins[:] = self._tile_origins[self._env_tile]

        if cfg.goal_vis or cfg.debug_vis:
            self._goal_markers = VisualizationMarkers(_GOAL_MARKER_CFG)
        if cfg.debug_vis:
            self._lidar_hit_markers = VisualizationMarkers(_LIDAR_BEAM_MARKER_CFG)
        if cfg.goal_vis or cfg.debug_vis:
            self.sim.add_render_callback("maze_debug_vis", self._debug_vis_callback)

    # ------------------------------------------------------------------
    # Scenario loading
    # ------------------------------------------------------------------

    def _load_scenario(self, cfg: "LeatherbackMazeEnvCfg") -> None:
        """Parse scenario.json and build per-tile spawn/goal tensors."""
        scenario_path = getattr(cfg, "scenario_path", None)
        if not scenario_path or not Path(scenario_path).is_file():
            raise FileNotFoundError(
                f"LeatherbackMazeEnv: scenario.json not found at '{scenario_path}'. "
                "Run envhub/environments/leatherback-maze-v1/maze_scene.py first to "
                "assemble maps/benchmark_world.usd and maps/scenario.json."
            )

        with open(scenario_path, encoding="utf-8") as fh:
            data = json.load(fh)

        device = cfg.sim.device

        self._num_mazes = data["metadata"]["num_mazes"]
        self._num_tiles = data["metadata"]["num_tiles"]

        # tile_origins[k] = world-frame origin of tile k  (shape: num_tiles × 3)
        tile_origins = [t["origin"] for t in data["tiles"]]
        self._tile_origins = torch.tensor(tile_origins, dtype=torch.float32, device=device)

        # Per-tile spawn/goal from the maze's selected pair index
        maze_map = {m["id"]: m for m in data["mazes"]}
        spawn_pos_list, spawn_yaw_list, goal_pos_list = [], [], []
        for tile_data in data["tiles"]:
            maze = maze_map[tile_data["maze"]]
            pair_idx = tile_data.get("pair", 0)
            pair = maze["spawn_goal_pairs"][pair_idx]
            spawn_pos_list.append(pair["spawn"]["pos"])
            spawn_yaw_list.append(pair["spawn"]["yaw"])
            goal_pos_list.append(pair["goal"]["pos"])

        self._spawn_local = torch.tensor(spawn_pos_list, dtype=torch.float32, device=device)
        self._spawn_yaw   = torch.tensor(spawn_yaw_list, dtype=torch.float32, device=device)
        self._goal_local  = torch.tensor(goal_pos_list,  dtype=torch.float32, device=device)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        """Reset: event manager handles robot teleport; we then set goals."""
        # Record goal-reaching before the teleport (see eval_compat.task_completed).
        if hasattr(self, "_succeeded"):
            robot = self.scene["robot"]
            dist = torch.norm(
                self.goal_pos_w[env_ids, :2] - robot.data.root_pos_w[env_ids, :2], dim=1
            )
            self._succeeded[env_ids] = dist < _GOAL_THRESHOLD
            # Success-radius curriculum: track reaching within the CURRENT (large)
            # threshold over a rolling window; when the rate clears 70%, shrink
            # the threshold toward 0.3 m (then start measuring the new radius).
            if self._goal_thresh > _GOAL_THRESHOLD + 1e-4:
                reached = dist < self._goal_thresh
                self._succ_n += int(reached.numel())
                self._succ_k += int(reached.sum().item())
                if self._succ_n >= 400:
                    if self._succ_k / self._succ_n > 0.70:
                        self._goal_thresh = max(_GOAL_THRESHOLD, self._goal_thresh * 0.85)
                        print(f"[curriculum] goal_thresh -> {self._goal_thresh:.3f} m", flush=True)
                    self._succ_n = 0; self._succ_k = 0
        super()._reset_idx(env_ids)
        self._update_goals(env_ids)

    def _update_goals(self, env_ids: torch.Tensor) -> None:
        tile_idx = self._env_tile[env_ids.long()]
        self.goal_pos_w[env_ids] = (
            self._tile_origins[tile_idx] + self._goal_local[tile_idx]
        )
        self._goal_just_reset[env_ids] = True

    # ------------------------------------------------------------------
    # Debug visualisation
    # ------------------------------------------------------------------

    def _debug_vis_callback(self, event) -> None:
        if not hasattr(self, "_goal_markers"):
            return
        goal_vis = self.goal_pos_w.clone()
        goal_vis[:, 2] = 0.15
        self._goal_markers.visualize(translations=goal_vis)

        if not hasattr(self, "_lidar_hit_markers"):
            return
        vis_env = self.cfg.viewer.env_index
        sensor   = self.scene.sensors["lidar"]
        ray_hits = sensor.data.ray_hits_w[vis_env]
        pos_w    = sensor.data.pos_w[vis_env]
        vec      = ray_hits - pos_w.unsqueeze(0)
        dists    = torch.norm(vec, dim=-1)
        valid    = torch.isfinite(dists) & (dists < 9.9)
        if not valid.any():
            return
        valid_hits  = ray_hits[valid].clone()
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
# Base env config
##


@configclass
class LeatherbackMazeEnvCfg(ManagerBasedRLEnvCfg):
    """Base configuration for maze navigation (no envhub binding)."""

    class_type = LeatherbackMazeEnv

    scene: MazeNavSceneCfg = MazeNavSceneCfg(num_envs=10, env_spacing=_TILE_PITCH)

    observations: ObservationsCfg  = ObservationsCfg()
    actions:      ActionsCfg       = ActionsCfg()
    rewards:      RewardsCfg       = RewardsCfg()
    terminations: TerminationsCfg  = TerminationsCfg()
    events:       EventCfg         = EventCfg()

    viewer: ViewerCfg = ViewerCfg(
        eye=(15.0, 15.0, 10.0),
        origin_type="world",
        env_index=0,
        asset_name="robot",
    )

    debug_vis: bool = False
    goal_vis:  bool = False

    # Filled in by LeatherbackMazeEnvCfg_Envhub.__post_init__
    scenario_path: str = ""
    # Success-radius curriculum start (training overrides large; eval = 0.3).
    goal_thresh_start: float = _GOAL_THRESHOLD

    def __post_init__(self):
        self.decimation        = 4          # 15 Hz policy (60 Hz physics)
        self.episode_length_s  = 30.0

        self.sim.dt              = 1.0 / 60.0
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material


##
# EnvHub-integrated configs
##


@configclass
class LeatherbackMazeEnvCfg_Envhub(LeatherbackMazeEnvCfg):
    """Maze env wired to the ``leatherback-maze-v1`` envhub bundle.

    ``env_id`` and ``scene_id`` are injected by
    ``eval_nav.managers.EnvironmentManager.build_env_cfg``.
    """

    env_id:   str      = "leatherback-maze-v1"
    scene_id: str | int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        # Phase-2 fine-tune is WARM-STARTED from a converged Nav-v0 navigator, so
        # there is no cold-start to bootstrap: train directly at the true 0.3 m
        # goal (no lazy success-radius curriculum, which produced imprecise
        # corridor-following). Eval (_Envhub_PLAY) is fixed at 0.3 m regardless.
        self.goal_thresh_start = _GOAL_THRESHOLD
        self._load_scene()

    def _load_scene(self) -> None:
        if not self.env_id:
            return

        from nepher import load_env  # type: ignore[import]

        env = load_env(self.env_id, category="navigation")
        bundle_path = env.cache_path  # pathlib.Path to bundle dir

        # The bundle is self-contained: maze_scene.py assembles benchmark_world.usd
        # and scenario.json on first call and caches them in maps/.
        scene_file = bundle_path / "maze_scene.py"
        if scene_file.is_file():
            import runpy
            ns = runpy.run_path(str(scene_file))
            ns["ensure_generated"](bundle_path)

        world_usd          = str(bundle_path / "maps" / "benchmark_world.usd")
        self.scenario_path = str(bundle_path / "maps" / "scenario.json")

        self.scene = _build_maze_scene(world_usd, self.scene.num_envs)


@configclass
class LeatherbackMazeEnvCfg_Envhub_PLAY(LeatherbackMazeEnvCfg_Envhub):
    """Evaluation variant: 10 envs (one per maze), no observation noise."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.goal_thresh_start = _GOAL_THRESHOLD   # eval: fixed 0.3 m, NO curriculum
        self.scene.num_envs = 10
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 30.0
        self.debug_vis = False
        self.goal_vis  = True
