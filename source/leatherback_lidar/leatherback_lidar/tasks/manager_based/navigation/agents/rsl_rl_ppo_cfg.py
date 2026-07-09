# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO runner configuration for the Leatherback LiDAR navigation task.

Observation space: 369 dims
  360 LiDAR + 2 goal_pos + 1 goal_dist + 1 heading + 2 lin_vel + 1 ang_vel + 2 action

Action space: 2 dims
  [linear_vel, angular_vel] in [-1, 1]

Network: MLP actor-critic with deeper hidden layers to handle the large
LiDAR input.  Observation normalisation is enabled so the network handles
the mixed-scale input (raw LiDAR [0,1] vs. velocities in m/s) gracefully.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class LeatherbackNavPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner for the Leatherback LiDAR navigation task."""

    num_steps_per_env = 32
    """Rollout horizon per environment.  Longer rollout is needed for the sparse
    goal-reached bonus to propagate back through longer maze paths."""

    max_iterations = 6000
    """Maximum training iterations.  Curriculum maze training requires more
    iterations than the simple scatter-obstacle baseline."""

    save_interval = 100
    """Checkpoint save frequency [iterations]."""

    experiment_name = "leatherback_lidar_maze"
    """Folder name under ``logs/rsl_rl/``."""

    empirical_normalization = False

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        # Normalise observations — important given the mixed [0,1] LiDAR and
        # SI-unit velocity inputs.
        actor_obs_normalization=True,
        critic_obs_normalization=True,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.015,    # default: exploration for from-scratch PPO
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
