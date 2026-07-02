"""Shared RRT* machinery: steering, collision checking, parent selection,
rewiring with cost propagation, KD-tree queries and tree surgery
(rerooting / pruning) used by the dynamic replanner.

Improvements over the original monolithic implementation:

* The edge to the default parent (the nearest node) is collision-checked
  before insertion; previously only edges to `near` candidates were
  checked, so paths could cut through obstacles.
* ``steer`` clips to the sample when it is closer than one step, and edge
  costs use the true euclidean distance instead of assuming a full step.
* ``rewire`` propagates cost changes to all descendants of a rewired
  node (children links are maintained), so downstream costs stay exact.
* Rewire radius shrinks as gamma * sqrt(log n / n) per Karaman &
  Frazzoli, capped by ``search_radius``, instead of a fixed radius.
* Nearest/near queries use an incremental KD-tree instead of an O(N)
  linear scan.
* The goal is connected exactly (collision-checked edge to the goal
  point) rather than terminating at any node within ``goal_radius``,
  and planning can optionally continue after the first solution to
  keep improving it (``stop_on_first_solution=False``), with informed
  (ellipsoidal) sampling restricted to the region that can still
  improve the incumbent path.
"""

import math

import numpy as np

from utils.occupancy_grid import is_free, segment_free, sample_free, free_cells
from utils.kdtree_wrapper import IncrementalKDTree


class Node:
    __slots__ = ('x', 'y', 'parent', 'children', 'cost')

    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.parent = None
        self.children = set()
        self.cost = 0.0

    def point(self):
        return (self.x, self.y)

    def dist(self, other):
        return math.hypot(self.x - other.x, self.y - other.y)


class BaseRRT:
    def __init__(self, M, start, goal, step_size=30.0, search_radius=60.0,
                 goal_radius=30.0, goal_sampling_probability=0.1,
                 max_iterations=5000, stop_on_first_solution=True,
                 informed=True, rng=None):
        self.map = M
        if not is_free(M, start):
            raise ValueError(f"start {tuple(start)} is not in free space")
        if not is_free(M, goal):
            raise ValueError(f"goal {tuple(goal)} is not in free space")
        self.start = Node(*start)
        self.goal = Node(*goal)
        self.step_size = float(step_size)
        self.search_radius = float(search_radius)
        self.goal_radius = float(goal_radius)
        self.goal_sampling_probability = goal_sampling_probability
        self.max_iterations = max_iterations
        self.stop_on_first_solution = stop_on_first_solution
        self.informed = informed
        self.rng = rng or np.random.default_rng()

        self.node_list = [self.start]
        self.kd = IncrementalKDTree()
        self.kd.add(self.start.point())

        # gamma for the shrinking rewire radius, derived from free-space area
        free_area = float(np.count_nonzero(M))
        self.gamma = 2.0 * math.sqrt(1.5 * free_area / math.pi)

        self.path = None
        self.goal_reached = False
        self.iterations_used = 0
        self._free_cells = free_cells(M)

    # ------------------------------------------------------------------ loop
    def plan(self):
        """Run the RRT* loop; returns the best path found (or None)."""
        for i in range(self.max_iterations):
            self.iterations_used = i + 1
            sample = self.sample()
            if sample is None:
                continue
            new_node = self._extend(sample)
            if new_node is None:
                continue
            self._try_connect_goal(new_node)
            if self.goal_reached and self.stop_on_first_solution:
                break
        if self.goal_reached:
            self.path = self._extract_path()
        return self.path

    def resume(self, max_iterations):
        """Continue growing the existing tree (used after dynamic replanning)."""
        self.max_iterations = max_iterations
        self.path = None
        return self.plan()

    # ------------------------------------------------------------- sampling
    def sample(self):
        """Uniform sampling with goal bias; informed after a first solution."""
        if self.rng.random() < self.goal_sampling_probability and not self.goal_reached:
            return self.goal.point()
        if self.goal_reached and self.informed:
            return self._sample_informed()
        return self._sample_uniform()

    def _sample_uniform(self):
        idx = self.rng.integers(0, len(self._free_cells))
        return tuple(map(float, self._free_cells[idx]))

    def _sample_informed(self):
        """Sample the ellipse where a point can still shorten the incumbent
        path (Informed RRT*, Gammell et al. 2014). Focal points are start
        and goal; the major axis is the current best cost."""
        c_best = self.goal.cost
        c_min = self.start.dist(self.goal)
        if not math.isfinite(c_best) or c_best <= c_min + 1e-9:
            return self._sample_uniform()
        center = ((self.start.x + self.goal.x) / 2.0, (self.start.y + self.goal.y) / 2.0)
        a = c_best / 2.0
        b = math.sqrt(max(c_best ** 2 - c_min ** 2, 0.0)) / 2.0
        theta = math.atan2(self.goal.y - self.start.y, self.goal.x - self.start.x)
        for _ in range(50):
            # uniform sample in unit disk, scaled and rotated into the ellipse
            r = math.sqrt(self.rng.random())
            phi = self.rng.random() * 2.0 * math.pi
            ux, uy = r * math.cos(phi) * a, r * math.sin(phi) * b
            x = center[0] + ux * math.cos(theta) - uy * math.sin(theta)
            y = center[1] + ux * math.sin(theta) + uy * math.cos(theta)
            if is_free(self.map, (x, y)):
                return (x, y)
        return self._sample_uniform()

    # ------------------------------------------------------------ extension
    def _extend(self, sample):
        """One RRT* extension: steer, choose parent, insert, rewire."""
        nearest = self.node_list[self.kd.nearest(sample)]
        new_point = self._steer(nearest.point(), sample)
        if new_point is None or not is_free(self.map, new_point):
            return None

        near_idx = self.kd.within(new_point, self._rewire_radius())
        near_nodes = [self.node_list[i] for i in near_idx]
        parent, cost = self._choose_parent(near_nodes, nearest, new_point)
        if parent is None:
            return None

        new_node = Node(*new_point)
        new_node.parent = parent
        new_node.cost = cost
        parent.children.add(new_node)
        self.node_list.append(new_node)
        self.kd.add(new_node.point())

        self._rewire(new_node, near_nodes)
        return new_node

    def _steer(self, from_point, to_point):
        """Move from `from_point` toward `to_point` by at most one step."""
        d = math.hypot(to_point[0] - from_point[0], to_point[1] - from_point[1])
        if d < 1e-9:
            return None
        if d <= self.step_size:
            return to_point
        t = self.step_size / d
        return (from_point[0] + t * (to_point[0] - from_point[0]),
                from_point[1] + t * (to_point[1] - from_point[1]))

    def _rewire_radius(self):
        n = len(self.node_list)
        r = self.gamma * math.sqrt(math.log(n + 1) / (n + 1))
        return min(max(r, self.step_size), self.search_radius)

    def _choose_parent(self, near_nodes, nearest, new_point):
        """Pick the collision-free parent minimizing cost-to-come."""
        candidates = near_nodes if near_nodes else [nearest]

        def total_cost(nd):
            return nd.cost + math.hypot(nd.x - new_point[0], nd.y - new_point[1])

        # candidates sorted by cost-to-come: the first collision-free one wins
        for node in sorted(candidates, key=total_cost):
            if segment_free(self.map, node.point(), new_point):
                return node, total_cost(node)
        return None, math.inf

    def _rewire(self, new_node, near_nodes):
        """Adopt `new_node` as parent for any near node it improves, and
        propagate the cost reduction to that node's entire subtree."""
        for near_node in near_nodes:
            if near_node is new_node.parent:
                continue
            new_cost = new_node.cost + new_node.dist(near_node)
            if new_cost < near_node.cost and segment_free(self.map, new_node.point(), near_node.point()):
                if near_node.parent is not None:
                    near_node.parent.children.discard(near_node)
                near_node.parent = new_node
                new_node.children.add(near_node)
                self._propagate_cost(near_node, new_cost)

    def _propagate_cost(self, node, new_cost):
        stack = [(node, new_cost)]
        while stack:
            nd, cost = stack.pop()
            nd.cost = cost
            for child in nd.children:
                stack.append((child, cost + nd.dist(child)))

    # ----------------------------------------------------------------- goal
    def _try_connect_goal(self, node):
        """Attach the goal through `node` if within reach and cheaper."""
        d = node.dist(self.goal)
        if d > self.goal_radius:
            return
        cost = node.cost + d
        if (not self.goal_reached or cost < self.goal.cost) and \
                segment_free(self.map, node.point(), self.goal.point()):
            if self.goal.parent is not None:
                self.goal.parent.children.discard(self.goal)
            self.goal.parent = node
            self.goal.cost = cost
            node.children.add(self.goal)
            self.goal_reached = True

    def _extract_path(self):
        path = []
        node = self.goal
        while node is not None:
            path.append((node.x, node.y))
            node = node.parent
        return path[::-1]

    # -------------------------------------------------- dynamic tree surgery
    def reroot(self, point, tolerance=1e-6):
        """Make the tree node at `point` the new root (robot's position).

        Reverses the parent chain from that node up to the old root and
        recomputes every cost from the new root. Used when the robot has
        advanced along the path and must replan mid-route.
        """
        new_root = self._find_node(point, tolerance)
        if new_root is None or new_root is self.start:
            return new_root is not None
        # reverse parent pointers along the chain new_root -> ... -> old root
        prev, node = None, new_root
        while node is not None:
            nxt = node.parent
            if prev is not None:
                node.children.discard(prev)
            if nxt is not None:
                nxt.children.discard(node)
                node.children.add(nxt)
            node.parent = prev
            prev, node = node, nxt
        self.start = new_root
        self._propagate_cost(new_root, 0.0)
        return True

    def _find_node(self, point, tolerance):
        idx = self.kd.nearest(point)
        node = self.node_list[idx]
        if math.hypot(node.x - point[0], node.y - point[1]) <= max(tolerance, 1.0):
            return node
        return None

    def prune_collisions(self):
        """Drop every subtree whose root edge collides with the (updated) map.

        Nodes reachable through unaffected branches are retained, so
        replanning reuses the surviving tree instead of restarting.
        """
        invalid = set()
        for node in self.node_list:
            if node in invalid:
                continue
            if node.parent is not None and not segment_free(self.map, node.parent.point(), node.point()):
                self._collect_subtree(node, invalid)

        if self.goal in invalid or (self.goal.parent is not None and (
                self.goal.parent in invalid or
                not segment_free(self.map, self.goal.parent.point(), self.goal.point()))):
            if self.goal.parent is not None:
                self.goal.parent.children.discard(self.goal)
            self.goal.parent = None
            self.goal.cost = 0.0
            self.goal_reached = False
            self.path = None
        invalid.discard(self.goal)

        if not invalid:
            return 0
        for node in invalid:
            if node.parent is not None and node.parent not in invalid:
                node.parent.children.discard(node)
        self.node_list = [n for n in self.node_list if n not in invalid]
        self.kd.rebuild_from([n.point() for n in self.node_list])
        return len(invalid)

    def _collect_subtree(self, root, out):
        stack = [root]
        while stack:
            nd = stack.pop()
            if nd in out:
                continue
            out.add(nd)
            stack.extend(nd.children)

    # ------------------------------------------------------------- helpers
    def to_points(self):
        return [n.point() for n in self.node_list]
