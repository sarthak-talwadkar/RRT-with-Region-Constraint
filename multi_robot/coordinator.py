"""Multi-robot planning on a shared occupancy grid.

Robots are planned sequentially in priority order. Corners are detected once
on the shared grid and reused by every RC-RRT* planner. Before planning
robot i, the committed paths of robots 0..i-1 are inflated by the robot
radius and added to a copy of the grid, so later robots cannot plan through
earlier robots' swept volumes.
"""

from corner_detection.radial_detector import detect_corners
from planners.rc_rrt_star import RCRRTStar
from planners.rrt_star import RRTStar
from utils.occupancy_grid import inflate_path


def plan_multi_robot(starts, goals, grid, planner='rc_rrt_star',
                     robot_radius=8, corners=None, planner_kwargs=None):
    """Plan one path per (start, goal) pair on a shared grid.

    Returns (paths, planners): one entry per robot, path is None on failure.
    Failed robots do not block later robots (nothing is inflated for them).
    """
    if len(starts) != len(goals):
        raise ValueError("starts and goals must have the same length")
    planner_kwargs = dict(planner_kwargs or {})

    if planner == 'rc_rrt_star' and corners is None:
        _, corners = detect_corners(grid)  # shared corner list, computed once

    paths = []
    planners = []
    for start, goal in zip(starts, goals):
        # committed paths of earlier robots become obstacles for this one
        augmented_grid = grid.copy()
        for prev_path in paths:
            if prev_path:
                inflate_path(augmented_grid, prev_path, robot_radius)

        if planner == 'rc_rrt_star':
            p = RCRRTStar(augmented_grid, start, goal, corners, **planner_kwargs)
        else:
            p = RRTStar(augmented_grid, start, goal, **planner_kwargs)
        p.plan()
        paths.append(p.path)
        planners.append(p)

    return paths, planners
