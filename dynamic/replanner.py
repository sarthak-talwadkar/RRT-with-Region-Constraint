"""Dynamic obstacle simulation with subtree-invalidation replanning.

The robot follows the planned path waypoint by waypoint. New disk
obstacles appear near the remaining path at random steps. When the
remaining path is blocked, the planner's tree is:

1. rerooted at the robot's current waypoint (parent chain reversed,
   costs recomputed), and
2. pruned of every subtree whose root edge now collides,

then planning resumes on the surviving tree — much cheaper than
restarting from scratch, since branches unaffected by the new obstacle
are reused.
"""

import numpy as np

from utils.occupancy_grid import is_free, segment_free


class DynamicReplanner:
    def __init__(self, planner, obstacle_radius=15, obstacle_probability=0.3,
                 max_obstacles=5, replan_iterations=4000, rng=None):
        self.planner = planner
        self.obstacle_radius = obstacle_radius
        self.obstacle_probability = obstacle_probability
        self.max_obstacles = max_obstacles
        self.replan_iterations = replan_iterations
        self.rng = rng or np.random.default_rng()

        self.robot_position = planner.start.point()
        self.obstacles = []          # centers of spawned obstacles
        self.path_history = []       # every path the robot committed to
        self.replan_count = 0
        self.pruned_nodes = 0

    def run(self, on_step=None):
        """Simulate navigation to the goal. Returns True if the goal was
        reached. `on_step(self)` is called after every waypoint for
        visualization hooks."""
        if self.planner.path is None:
            self.planner.plan()
        if self.planner.path is None:
            return False
        self.path_history.append(list(self.planner.path))

        path = self.planner.path
        i = 0
        while i < len(path):
            self.robot_position = path[i]

            # randomly spawn an obstacle ahead on the remaining path
            if (len(self.obstacles) < self.max_obstacles and i + 2 < len(path)
                    and self.rng.random() < self.obstacle_probability):
                self._spawn_obstacle(path[i + 1:])

            # check the remaining path against the (possibly updated) grid
            if not self._remaining_path_free(path, i):
                path = self._replan()
                if path is None:
                    return False
                i = 0
                self.path_history.append(list(path))

            if on_step is not None:
                on_step(self)
            i += 1

        return True

    # ------------------------------------------------------------ internals
    def _spawn_obstacle(self, remaining_path):
        """Place a disk obstacle centered near a point of the remaining path,
        keeping clear of the robot itself."""
        candidates = [p for p in remaining_path
                      if np.hypot(p[0] - self.robot_position[0],
                                  p[1] - self.robot_position[1]) > 2 * self.obstacle_radius]
        if not candidates:
            return
        center = candidates[self.rng.integers(0, len(candidates))]
        jitter = self.rng.uniform(-self.obstacle_radius, self.obstacle_radius, size=2)
        cx, cy = int(center[0] + jitter[0]), int(center[1] + jitter[1])

        M = self.planner.map
        r = self.obstacle_radius
        y0, y1 = max(0, cy - r), min(M.shape[0], cy + r + 1)
        x0, x1 = max(0, cx - r), min(M.shape[1], cx + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        M[y0:y1, x0:x1][(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 0
        self.obstacles.append((cx, cy))

    def _remaining_path_free(self, path, i):
        if not is_free(self.planner.map, path[i]):
            return False
        for j in range(i, len(path) - 1):
            if not segment_free(self.planner.map, path[j], path[j + 1]):
                return False
        return True

    def _replan(self):
        """Reroot at the robot, prune invalidated subtrees, resume planning."""
        self.replan_count += 1
        if not self.planner.reroot(self.robot_position):
            # robot's waypoint got swallowed by an obstacle: nothing to do
            return None
        self.pruned_nodes += self.planner.prune_collisions()
        return self.planner.resume(self.replan_iterations)
