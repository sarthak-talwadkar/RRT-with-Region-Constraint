"""Dynamic obstacle handling: subtree invalidation and tree-reuse replanning.

When a new obstacle appears on the planned path the old approach was to
throw the whole tree away and replan from scratch. Here instead:

  1. The tree is re-rooted at the robot's current node (parent pointers along
     the branch back to the old root are reversed, costs recomputed) —
     everything already explored stays useful.
  2. Subtrees whose connecting edge now collides with the updated occupancy
     grid are pruned (`prune_invalid_subtrees`).
  3. If a surviving node still reaches the goal region, its path is returned
     immediately; otherwise the planner keeps growing the retained tree.

This is the "subtree invalidation" strategy from the README, with the
retained portion of the tree actually reused rather than discarded.
"""

import time

from utils.kdtree_wrapper import IncrementalKDTree
from utils.occupancy_grid import add_obstacle, bresenham, is_occupied


class Robot:
    """Minimal robot that teleports between waypoints (simulation stand-in)."""

    def __init__(self, position, move_delay=0.0):
        self.position = tuple(position)
        self.move_delay = move_delay
        self.trajectory = [self.position]

    def move_to(self, position):
        self.position = tuple(position)
        self.trajectory.append(self.position)
        if self.move_delay:
            time.sleep(self.move_delay)


def path_blocked(M, path, from_index=0):
    """Return the index of the first path segment in collision, or None."""
    for i in range(max(1, from_index + 1), len(path)):
        for point in bresenham(path[i - 1], path[i]):
            if is_occupied(M, point):
                return i
    return None


def reroot_tree(planner, new_root):
    """Re-root the planner's tree at an existing node.

    Reverses the parent pointers along the branch from new_root back to the
    old root, then recomputes every node's cost from the new root.
    """
    chain = []
    node = new_root
    while node is not None:
        chain.append(node)
        node = node.parent
    # reverse each parent link along the branch: chain[i+1] was the parent
    # of chain[i]; afterwards chain[i] is the parent of chain[i+1]
    for i in range(len(chain) - 1):
        child, parent = chain[i], chain[i + 1]
        parent.children.remove(child)
        child.children.append(parent)
        parent.parent = child
    new_root.parent = None
    new_root.cost = 0.0
    # recompute all costs from the new root
    stack = [new_root]
    while stack:
        current = stack.pop()
        for child in current.children:
            child.cost = current.cost + current.distance_to(child)
            stack.append(child)
    planner.start = new_root


def prune_invalid_subtrees(planner):
    """Drop every subtree whose node or connecting edge collides with the
    (updated) occupancy grid. Returns the number of surviving nodes."""
    root = planner.start
    survivors = []
    stack = [root]
    while stack:
        node = stack.pop()
        survivors.append(node)
        valid_children = []
        for child in node.children:
            if planner.is_obstacle_free(child) and planner.is_collision_free(node, child):
                valid_children.append(child)
                stack.append(child)
            else:
                child.parent = None  # detach the whole invalid subtree
        node.children = valid_children

    planner.node_list = survivors
    planner.kd_tree = IncrementalKDTree(rebuild_every=planner.kdtree_rebuild_every)
    for node in survivors:
        planner.kd_tree.add(node.position())
    return len(survivors)


def replan_from(planner, current_position):
    """Replan after a map update, reusing the retained tree.

    Assumes the new obstacles are already present in planner.map. Returns
    the new path (list of points) or None if no path was found.
    """
    # locate the tree node the robot is at (robot follows tree waypoints)
    idx = planner.kd_tree.nearest(current_position)
    current_node = planner.node_list[idx]

    reroot_tree(planner, current_node)
    prune_invalid_subtrees(planner)

    # a surviving node may already reach the goal region
    planner.path = None
    planner.goal_reached = False
    best = None
    for node in planner.node_list:
        if planner.reached_goal(node) and (best is None or node.cost < best.cost):
            best = node
    if best is not None:
        planner.path = planner.generate_path(best)
        planner.goal_reached = True
        return planner.path

    # otherwise keep growing the retained tree
    planner.plan()
    return planner.path


def simulate_navigation(planner, n_dynamic=3, obstacle_radius=8, rng=None,
                        on_step=None, max_replans=20):
    """Follow the planned path while dynamic obstacles appear on it.

    Spawns `n_dynamic` obstacles at random moments, each placed directly on
    an upcoming path segment (so replanning is always exercised). Returns a
    history dict with the robot trajectory, every path used, obstacle
    positions, and replanning statistics.
    """
    import random as _random
    rng = rng or _random

    if not planner.path:
        raise ValueError("planner has no initial path; call plan() first")

    robot = Robot(planner.path[0])
    all_paths = [list(planner.path)]
    obstacles = []
    replans = 0
    replan_times = []

    path = list(planner.path)
    i = 1
    remaining_spawns = n_dynamic
    while i < len(path):
        # spawn a dynamic obstacle on the upcoming path with some probability
        steps_left = len(path) - i
        if remaining_spawns > 0 and steps_left > 2 and rng.random() < remaining_spawns / steps_left:
            spawn_idx = rng.randint(i + 1, len(path) - 2)
            obstacle = path[spawn_idx]
            add_obstacle(planner.map, obstacle, obstacle_radius)
            obstacles.append(obstacle)
            remaining_spawns -= 1

        # check the remaining path against the current grid
        if path_blocked(planner.map, path, from_index=i - 1) is not None:
            if replans >= max_replans:
                return {'robot': robot, 'paths': all_paths, 'obstacles': obstacles,
                        'replans': replans, 'replan_times': replan_times,
                        'reached_goal': False}
            t0 = time.time()
            new_path = replan_from(planner, robot.position)
            replan_times.append(time.time() - t0)
            replans += 1
            if not new_path:
                return {'robot': robot, 'paths': all_paths, 'obstacles': obstacles,
                        'replans': replans, 'replan_times': replan_times,
                        'reached_goal': False}
            path = list(new_path)
            all_paths.append(path)
            i = 1
            continue

        robot.move_to(path[i])
        if on_step is not None:
            on_step(robot, path, obstacles)
        i += 1

    return {'robot': robot, 'paths': all_paths, 'obstacles': obstacles,
            'replans': replans, 'replan_times': replan_times, 'reached_goal': True}
