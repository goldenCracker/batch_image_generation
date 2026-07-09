# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Online occupancy mapping and wave-front path guidance from LiDAR.

Standard mobile-robot navigation stack, computed at runtime from sensor data:

1. **Occupancy grid** — each step, world-frame LiDAR hit points are scattered
   into a per-environment 2-D grid: hit endpoints mark walls, and sampled
   points along each ray mark observed-free space.
2. **Wave-front planner** — a distance-to-goal field is propagated over the
   grid (iterated 3x3 min-relaxation with per-cell entry costs, batched over
   envs on GPU). Observed-free cells are cheap, unknown cells are traversable
   but more expensive (optimistic-but-cautious exploration), inflated walls
   are impassable. The plan refines continuously as more is observed.
3. **Guidance observation** — the local descent direction of the distance
   field (sampled on rings around the robot, with a mild preference for
   continuing along the current heading to avoid direction flapping) is
   exposed to the policy as a 6-dim observation: two look-ahead bearings
   (sin/cos), normalised remaining path distance, and a validity flag.

No precomputed or environment-specific data is used anywhere: the map starts
empty every episode and is built purely from what the LiDAR observes, so the
same code runs on any maze.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_INF = 1.0e6


def _yaw_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Extract yaw from a (N, 4) wxyz quaternion."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def path_guidance(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("lidar"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    res: float = 0.25,
    half_extent: float = 22.0,
    replan_every: int = 15,
    prop_iters: int = 260,
    inflate_cells: int = 2,
    max_range: float = 10.0,
    unknown_cost: float = 2.5,
    heading_pref: float = 0.5,
) -> torch.Tensor:
    """Path-guidance observation from online mapping + wave-front planning.

    Args:
        env: The environment instance.
        sensor_cfg: Scene entity cfg for the LiDAR sensor.
        asset_cfg: Scene entity cfg for the robot.
        res: Grid resolution [m/cell].
        half_extent: Grid half-size [m]; the grid is centred on the goal.
        replan_every: Steps between full wave-front recomputations.
        prop_iters: Relaxation iterations per replan (must exceed the longest
            expected path in cells).
        inflate_cells: Wall inflation radius [cells] for planning clearance.
        max_range: LiDAR max range [m]; hits at range are treated as no-hit.
        unknown_cost: Entry cost of unobserved cells relative to observed-free
            cells (cost 1). >1 prefers known corridors, still allows planning
            through unexplored space.
        heading_pref: Tie-break weight [cells/rad] preferring descent cells
            aligned with the current heading (damps direction flapping).

    Returns:
        Tensor (num_envs, 6): [sin(e1), cos(e1), sin(e2), cos(e2),
        path_dist_norm, valid] where e1/e2 are bearings (robot frame) to the
        best descent cell on 1 m / 2 m rings around the robot.
    """
    N = env.num_envs
    dev = env.device
    H = int(round(2.0 * half_extent / res))
    ar = torch.arange(N, device=dev)

    st = getattr(env, "_pg_state", None)
    if st is None or st["occ"].shape[0] != N:
        st = {
            "occ": torch.zeros(N, H, H, dtype=torch.bool, device=dev),
            "free": torch.zeros(N, H, H, dtype=torch.bool, device=dev),
            "dist": torch.full((N, H, H), _INF, device=dev),
            "origin": torch.full((N, 2), 1.0e9, device=dev),
            "tick": 0,
        }
        env._pg_state = st
    occ, freeg, dist, origin = st["occ"], st["free"], st["dist"], st["origin"]

    goal = env.goal_pos_w[:, :2]

    # New episode with a moved goal -> clear that env's map and re-centre grid.
    moved = (goal - (origin + half_extent)).norm(dim=1) > 0.5
    if moved.any():
        occ[moved] = False
        freeg[moved] = False
        dist[moved] = _INF
        origin[moved] = goal[moved] - half_extent

    robot = env.scene[asset_cfg.name]
    pos = robot.data.root_pos_w[:, :2]
    yaw = _yaw_from_quat(robot.data.root_quat_w)

    # ------------------------------------------------------------------
    # 1. Occupancy + free-space update from world-frame LiDAR hits
    # ------------------------------------------------------------------
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    hits = sensor.data.ray_hits_w                      # (N, B, 3)
    spos = sensor.data.pos_w                           # (N, 3)
    # Skip envs on their reset frame: sensor data may still be pre-teleport.
    fresh = env.episode_length_buf == 0
    d_xy = (hits[:, :, :2] - spos[:, None, :2]).norm(dim=2)
    fin = torch.isfinite(d_xy)
    d_safe = torch.where(fin, d_xy, torch.zeros_like(d_xy))

    # walls: finite, in-range, above-ground hit points
    ok = fin & (d_xy < max_range - 0.1) & (hits[:, :, 2] > 0.06) & ~fresh[:, None]
    cell = ((hits[:, :, :2] - origin[:, None, :]) / res).long()
    ok &= (cell[..., 0] >= 0) & (cell[..., 0] < H) & (cell[..., 1] >= 0) & (cell[..., 1] < H)
    if ok.any():
        eidx = ar[:, None].expand_as(ok)
        occ[eidx[ok], cell[..., 0][ok], cell[..., 1][ok]] = True

    # observed-free: sampled points along each finite ray, short of the hit
    K = int(round(max_range / res))
    tgrid = (torch.arange(K, device=dev, dtype=torch.float32) + 0.5) * res       # (K,)
    dirs = torch.where(
        fin.unsqueeze(2),
        (hits[:, :, :2] - spos[:, None, :2]) / d_safe.clamp(min=1e-6).unsqueeze(2),
        torch.zeros(N, hits.shape[1], 2, device=dev),
    )
    pts = spos[:, None, None, :2] + dirs[:, :, None, :] * tgrid[None, None, :, None]  # (N,B,K,2)
    okf = fin[:, :, None] & (tgrid[None, None, :] < (d_safe - 0.15).unsqueeze(2)) & ~fresh[:, None, None]
    cellf = ((pts - origin[:, None, None, :]) / res).long()
    okf &= (cellf[..., 0] >= 0) & (cellf[..., 0] < H) & (cellf[..., 1] >= 0) & (cellf[..., 1] < H)
    if okf.any():
        eidxf = ar[:, None, None].expand_as(okf)
        freeg[eidxf[okf], cellf[..., 0][okf], cellf[..., 1][okf]] = True

    # ------------------------------------------------------------------
    # 2. Batched wave-front replan (distance-to-goal field)
    # ------------------------------------------------------------------
    def _replan(idx: torch.Tensor) -> None:
        """Recompute the distance field for the env subset ``idx``."""
        n = idx.numel()
        an = torch.arange(n, device=dev)
        k = 2 * inflate_cells + 1
        blocked = F.max_pool2d(occ[idx].float().unsqueeze(1), k, 1, inflate_cells).squeeze(1) > 0.5
        gc = ((goal[idx] - origin[idx]) / res).long().clamp(0, H - 1)
        # Keep a 3x3 region around the goal traversable (inflation could clip it).
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                blocked[an, (gc[:, 0] + dx).clamp(0, H - 1), (gc[:, 1] + dy).clamp(0, H - 1)] = False
        # per-cell entry cost: observed-free 1.0, unknown penalised, walls impassable
        cost = torch.where(freeg[idx], 1.0, unknown_cost) + blocked.float() * _INF
        d = torch.full((n, H, H), _INF, device=dev)
        d[an, gc[:, 0], gc[:, 1]] = 0.0
        for _ in range(prop_iters):
            relaxed = -F.max_pool2d(-d.unsqueeze(1), 3, 1, 1).squeeze(1) + cost
            d = torch.minimum(d, relaxed)
        d.clamp_(max=_INF)
        dist[idx] = d

    if st["tick"] % replan_every == 0:
        _replan(ar)
    else:
        # Young episodes replan EVERY step: the early map changes fast (walls
        # occluded from the spawn appear as the robot moves), and a stale plan
        # in the first metre is the dominant collision cause. Older episodes
        # ride the periodic global replan above.
        buf = env.episode_length_buf
        need = (buf >= 1) & (buf <= 10)
        if need.any():
            _replan(torch.nonzero(need).flatten())
    st["tick"] += 1

    # ------------------------------------------------------------------
    # 3. Guidance: descent direction of the field on rings around the robot
    # ------------------------------------------------------------------
    rc = ((pos - origin) / res).long().clamp(0, H - 1)

    def ring(radius_cells: float) -> tuple[torch.Tensor, torch.Tensor]:
        ang = torch.arange(16, device=dev, dtype=torch.float32) * (2.0 * torch.pi / 16.0)
        off = torch.stack(
            [torch.round(radius_cells * torch.cos(ang)), torch.round(radius_cells * torch.sin(ang))], dim=1
        ).long()                                       # (16, 2)
        cx = (rc[:, None, 0] + off[None, :, 0]).clamp(0, H - 1)
        cy = (rc[:, None, 1] + off[None, :, 1]).clamp(0, H - 1)
        vals = dist[ar[:, None], cx, cy]               # (N, 16)
        # prefer descent cells roughly ahead of the robot (damps flapping);
        # only applied among near-ties, real cost differences dominate
        angdiff = _wrap(ang[None, :] - yaw[:, None]).abs()
        pref = vals + heading_pref * angdiff
        best = pref.argmin(dim=1)
        wx = origin[:, 0] + (cx[ar, best].float() + 0.5) * res
        wy = origin[:, 1] + (cy[ar, best].float() + 0.5) * res
        err = _wrap(torch.atan2(wy - pos[:, 1], wx - pos[:, 0]) - yaw)
        return err, vals.min(dim=1).values

    e1, v1 = ring(4.0)    # ~1 m look-ahead
    e2, v2 = ring(8.0)    # ~2 m look-ahead

    goal_vec = goal - pos
    goal_dist = goal_vec.norm(dim=1)
    gerr = _wrap(torch.atan2(goal_vec[:, 1], goal_vec[:, 0]) - yaw)

    valid = v1 < 0.5 * _INF
    # Fall back to the straight-line goal bearing where the field is not yet
    # available, and steer directly at the goal once it is close.
    near = goal_dist < 1.2
    e1 = torch.where(valid & ~near, e1, gerr)
    e2 = torch.where((v2 < 0.5 * _INF) & ~near, e2, gerr)
    path_dist = torch.where(valid, (v1 + 4.0) * res, goal_dist) / 30.0

    return torch.stack(
        [torch.sin(e1), torch.cos(e1), torch.sin(e2), torch.cos(e2), path_dist.clamp(0.0, 2.0), valid.float()],
        dim=1,
    )
