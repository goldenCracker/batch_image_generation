# Copyright (c) 2026, Nepher Robotics
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Leatherback LiDAR maze navigation package."""

from . import tasks  # noqa: F401

# Re-export wrap_for_eval so eval-nav's EnvironmentManager can discover it via
# `task_module.wrap_for_eval` when task_module="leatherback_lidar".
from .tasks.manager_based.navigation.eval_compat import wrap_for_eval  # noqa: F401
