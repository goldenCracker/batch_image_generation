# task-leatherback-lidar

IsaacLab RL task: a **Leatherback** (Ackermann-drive) robot navigates a randomised
obstacle field to a goal using a 360° LiDAR sensor. A PPO policy maps LiDAR ranges,
goal-relative pose, and robot velocity to `[linear_velocity, angular_velocity]` commands.


## Robot

| Property | Value |
|---|---|
| Drive | Ackermann (4-wheel drive, 2-axis front steering) |
| Max linear velocity | 3.0 m/s |
| Max angular velocity | 3.0 rad/s |
| LiDAR | 360° horizontal, 1° resolution, 10 m range |

## Environment

6 randomised box-wall obstacles on a flat ground plane, repositioned each episode.
Goal sampled 3–7 m from robot spawn.

## Registered environments

| ID | Description |
|---|---|
| `Nepher-Leatherback-Lidar-Nav-v0` | Training — 512 envs, noise on |
| `Nepher-Leatherback-Lidar-Nav-Play-v0` | Evaluation — 16 envs, noise off |
| `Nepher-Leatherback-Lidar-Maze-Envhub-v0` | EnvHub training — 10 deterministic mazes |
| `Nepher-Leatherback-Lidar-Maze-Envhub-Play-v0` | EnvHub evaluation — noise off |

## Installation

```bash
isaaclab.bat -p -m pip install -e source/task-leatherback-lidar/source/leatherback_lidar
```

The robot USD asset is bundled in the package and resolved automatically — no external
path required.

## Training

```bash
isaaclab.bat -p scripts/rsl_rl/train.py \
    --task Nepher-Leatherback-Lidar-Nav-v0 --headless
```

| Flag | Effect |
|---|---|
| `--num_envs N` | Override parallel environment count |
| `--max_iterations N` | Cap PPO iterations |
| `--resume` | Resume from latest checkpoint |
| `--checkpoint <path>` | Resume from a specific `.pt` file |

## Evaluation

```bash
isaaclab.bat -p scripts/rsl_rl/play.py \
    --task Nepher-Leatherback-Lidar-Nav-Play-v0
```

| Flag | Effect |
|---|---|
| `--checkpoint <path>` | Load a specific `.pt` checkpoint |
| `--video` | Record rollout video |
| `--real-time` | Throttle to real-time speed |

## EnvHub — deterministic mazes

3 open-maze USD files (4×4, 5×5, 7×7) tiled into a composite stage; each maze
defines 10 spawn/goal pairs in `scenario.json`. Each environment gets a fixed
tile (no RNG).

```bash
# Train
isaaclab.bat -p scripts/rsl_rl/train.py \
    --task Nepher-Leatherback-Lidar-Maze-Envhub-v0 --headless

# Evaluate
isaaclab.bat -p scripts/rsl_rl/play.py \
    --task Nepher-Leatherback-Lidar-Maze-Envhub-Play-v0
```

## License

Copyright (c) 2026, Nepher Robotics. All rights reserved.  
Distributed under the [BSD 3-Clause License](LICENSE).
