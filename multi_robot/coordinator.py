"""Prioritized multi-robot planning on a shared occupancy grid.

Robots plan sequentially in priority order. Corners are detected once
and shared by every RC-RRT* planner. Each committed path is inflated by
the robot footprint and added as an obstacle to the grid seen by
lower-priority robots, so planned trajectories never cross.
"""

import numpy as np

from corner_detection import find_corners
from planners import RRTStar, RCRRTStar
from utils.occupancy_grid import inflate_path


def plan_multi_robot(M, starts, goals, planner='rc_rrt_star', robot_radius=10,
                     corners=None, rng=None, **planner_kwargs):
    """Plan one path per (start, goal) pair. Returns a list of paths
    (None where planning failed) and the list of planners for inspection."""
    if len(starts) != len(goals):
        raise ValueError("starts and goals must have the same length")

    if planner == 'rc_rrt_star' and corners is None:
        _, corners = find_corners(M, rng=rng)  # shared corner list

    paths, planners = [], []
    for start, goal in zip(starts, goals):
        augmented = M.copy()
        for prev_path in paths:
            if prev_path:
                inflate_path(augmented, prev_path, robot_radius)
        # a higher-priority path may run over this robot's own start/goal;
        # restore truly-free cells around both so its query stays solvable
        # (robots occupy those spots at different times)
        for center in (start, goal):
            _clear_disk(augmented, M, center, 3 * robot_radius)

        if planner == 'rc_rrt_star':
            p = RCRRTStar(augmented, start, goal, corners, rng=rng, **planner_kwargs)
        else:
            p = RRTStar(augmented, start, goal, rng=rng, **planner_kwargs)
        paths.append(p.plan())
        planners.append(p)

    return paths, planners


def _clear_disk(augmented, original, center, radius):
    """Reset cells within `radius` of `center` to their original free state."""
    cx, cy = int(center[0]), int(center[1])
    r = int(radius)
    y0, y1 = max(0, cy - r), min(original.shape[0], cy + r + 1)
    x0, x1 = max(0, cx - r), min(original.shape[1], cx + r + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    augmented[y0:y1, x0:x1][disk] = original[y0:y1, x0:x1][disk]
