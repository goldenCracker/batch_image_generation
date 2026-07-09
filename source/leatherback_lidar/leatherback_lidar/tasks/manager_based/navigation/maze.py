# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Obstacle configuration for the Leatherback LiDAR navigation task.

Design philosophy — "maze-like but not just maze"
--------------------------------------------------
Rather than a strict grid maze (which is hard to generate fast, imposes a
regular structure the policy can exploit, and is expensive with many kinematic
bodies), the environment uses **randomised wall segments** scattered across the
arena.  At low density these create an open obstacle course; at high density
the overlapping wall corridors produce genuine maze-like path-finding without
a rigid grid.

All complexity comes from two curriculum axes:

  1. **Obstacle count** — how many of the N_MAX_OBSTACLES slots are active
     (unused slots are parked underground at z = PARK_Z)
  2. **Placement density** — the bounding box shrinks slightly at higher levels
     so walls pack closer together

Obstacle geometry is fixed at 1.5 m × 0.2 m × 0.6 m for all slots so that
the LiDAR always sees walls of the same scale, giving the policy a consistent
input representation across curriculum stages.

The obstacle slots are declared as *module-level RigidObjectCfg instances* and
assigned as **explicit class attributes** on NavSceneCfg.  This is critical:
IsaacLab's InteractiveScene discovers scene entities through
``dataclasses.fields()``, which only sees declared fields — not attributes
added dynamically via ``setattr`` in ``__post_init__``.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------

OBSTACLE_LENGTH: float = 1.5
"""Wall segment length [m]."""

OBSTACLE_WIDTH: float = 0.2
"""Wall segment thickness [m]."""

OBSTACLE_HEIGHT: float = 0.6
"""Wall segment height [m]."""

OBSTACLE_HALF_H: float = OBSTACLE_HEIGHT / 2.0

N_MAX_OBSTACLES: int = 24
"""Total kinematic wall slots per environment (24 × 512 = 12 288 kinematic bodies)."""

PARK_Z: float = -10.0
"""Z-coordinate for inactive (parked) obstacle slots."""

# ---------------------------------------------------------------------------
# Curriculum difficulty levels
# ---------------------------------------------------------------------------

LEVELS: list[dict] = [
    # Level 0 — warm-up: sparse walls, generous spawn room, short goal range
    {
        "n_active": 6,
        "x_range": (-3.5, 3.5),
        "y_range": (-3.5, 3.5),
        "spawn_clearance": 1.2,
        "goal_min_dist": 2.5,
        "goal_max_dist": 5.0,
    },
    # Level 1 — easy: moderate walls, standard arena
    {
        "n_active": 10,
        "x_range": (-3.5, 3.5),
        "y_range": (-3.5, 3.5),
        "spawn_clearance": 1.2,
        "goal_min_dist": 3.0,
        "goal_max_dist": 6.0,
    },
    # Level 2 — medium: many walls, slightly tighter arena
    {
        "n_active": 16,
        "x_range": (-4.0, 4.0),
        "y_range": (-4.0, 4.0),
        "spawn_clearance": 1.0,
        "goal_min_dist": 3.5,
        "goal_max_dist": 6.5,
    },
    # Level 3 — hard: all walls active, densest packing, farthest goals
    {
        "n_active": 24,
        "x_range": (-4.5, 4.5),
        "y_range": (-4.5, 4.5),
        "spawn_clearance": 1.0,
        "goal_min_dist": 4.0,
        "goal_max_dist": 7.0,
    },
]

N_LEVELS: int = len(LEVELS)

# Goal clearance from obstacle centres (half-diagonal of a 1.5×0.2 box + margin)
GOAL_OBS_CLEARANCE: float = 0.78 + 0.5  # ≈ 1.28 m

# ---------------------------------------------------------------------------
# Obstacle scene configs
# ---------------------------------------------------------------------------

_OBSTACLE_SPAWN = sim_utils.CuboidCfg(
    size=(OBSTACLE_LENGTH, OBSTACLE_WIDTH, OBSTACLE_HEIGHT),
    rigid_props=sim_utils.RigidBodyPropertiesCfg(
        kinematic_enabled=True,
        max_linear_velocity=0.0,
        max_angular_velocity=0.0,
        max_depenetration_velocity=1.0,
    ),
    mass_props=sim_utils.MassPropertiesCfg(mass=1000.0),
    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
    visual_material=sim_utils.PreviewSurfaceCfg(
        diffuse_color=(0.55, 0.45, 0.35),
        metallic=0.0,
        roughness=0.8,
    ),
)

_OBSTACLE_PROTO = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Obstacle_0",
    spawn=_OBSTACLE_SPAWN,
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, PARK_Z),
    ),
)

# One RigidObjectCfg per slot — these become explicit class attributes on
# NavSceneCfg so that IsaacLab's dataclass-based entity discovery works.
OBSTACLE_CFGS: list[RigidObjectCfg] = [
    _OBSTACLE_PROTO.replace(prim_path=f"{{ENV_REGEX_NS}}/Obstacle_{i}")
    for i in range(N_MAX_OBSTACLES)
]
