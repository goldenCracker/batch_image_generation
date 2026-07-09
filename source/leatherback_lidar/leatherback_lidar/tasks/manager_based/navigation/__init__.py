# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Leatherback LiDAR maze-navigation task.

Registered environments
-----------------------
  Nepher-Leatherback-Lidar-Nav-v0                   Training, random obstacles (512 envs)
  Nepher-Leatherback-Lidar-Nav-Play-v0              Evaluation, random obstacles (16 envs)

  Nepher-Leatherback-Lidar-Maze-Envhub-v0           Training, deterministic mazes (EnvHub)
  Nepher-Leatherback-Lidar-Maze-Envhub-Play-v0      Evaluation, deterministic mazes (EnvHub)
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Nepher-Leatherback-Lidar-Nav-v0",
    entry_point=f"{__name__}.navigation_env_cfg:LeatherbackNavEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.navigation_env_cfg:LeatherbackNavEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LeatherbackNavPPORunnerCfg",
    },
)

gym.register(
    id="Nepher-Leatherback-Lidar-Nav-Play-v0",
    entry_point=f"{__name__}.navigation_env_cfg:LeatherbackNavEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.navigation_env_cfg:LeatherbackNavEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LeatherbackNavPPORunnerCfg",
    },
)

# ---------------------------------------------------------------------------
# Deterministic maze benchmark (EnvHub)
# ---------------------------------------------------------------------------

gym.register(
    id="Nepher-Leatherback-Lidar-Maze-Envhub-v0",
    entry_point=f"{__name__}.navigation_env_cfg_maze:LeatherbackMazeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.navigation_env_cfg_maze:LeatherbackMazeEnvCfg_Envhub",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LeatherbackNavPPORunnerCfg",
    },
)

gym.register(
    id="Nepher-Leatherback-Lidar-Maze-Envhub-Play-v0",
    entry_point=f"{__name__}.navigation_env_cfg_maze:LeatherbackMazeEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.navigation_env_cfg_maze:LeatherbackMazeEnvCfg_Envhub_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:LeatherbackNavPPORunnerCfg",
    },
)
