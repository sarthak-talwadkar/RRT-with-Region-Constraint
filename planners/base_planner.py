"""Shared RRT* machinery: tree nodes, steering, collision checking,
parent selection, rewiring and KD-tree accelerated neighbor queries.

Concrete planners (RRTStar, RCRRTStar) only override `sample_free`.
"""

import math
import random

from utils.kdtree_wrapper import IncrementalKDTree
from utils.occupancy_grid import bresenham, is_free, is_occupied, sample_free


class Node:
    __slots__ = ('x', 'y', 'parent', 'children', 'cost')

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.children = []
        self.cost = 0.0

    def position(self):
        return (self.x, self.y)

    def distance_to(self, other):
        return math.hypot(self.x - other.x, self.y - other.y)


class BaseRRTPlanner:
    """RRT* with KD-tree nearest-neighbor search and cost propagation on rewire."""

    def __init__(self, M, start, goal, step_size=20.0, search_radius=50.0,
                 goal_radius=30.0, goal_sampling_probability=0.1,
                 max_iterations=5000, kdtree_rebuild_every=100, rng=None):
        self.map = M
        self.start = Node(start[0], start[1])
        self.goal = Node(goal[0], goal[1])
        self.step_size = step_size
        self.search_radius = search_radius
        self.goal_radius = goal_radius
        self.goal_sampling_probability = goal_sampling_probability
        self.max_iterations = max_iterations
        self.kdtree_rebuild_every = kdtree_rebuild_every
        self.rng = rng or random

        self.node_list = []
        self.kd_tree = IncrementalKDTree(rebuild_every=kdtree_rebuild_every)
        self._add_node(self.start)
        self.path = None
        self.goal_reached = False
        self.iterations_used = 0

    # -- tree bookkeeping ------------------------------------------------

    def _add_node(self, node):
        self.node_list.append(node)
        self.kd_tree.add(node.position())

    def _set_parent(self, node, parent, cost):
        if node.parent is not None:
            node.parent.children.remove(node)
        node.parent = parent
        node.cost = cost
        if parent is not None:
            parent.children.append(node)

    def _propagate_cost(self, node):
        """Push a cost improvement down to all descendants after rewiring."""
        stack = [node]
        while stack:
            current = stack.pop()
            for child in current.children:
                child.cost = current.cost + current.distance_to(child)
                stack.append(child)

    # -- core RRT* loop ---------------------------------------------------

    def plan(self):
        """Grow the tree until the goal region is reached or iterations run out."""
        for i in range(self.max_iterations):
            self.iterations_used = i + 1
            rand_node = self.sample_free()
            nearest_node = self.nearest(rand_node)
            new_node = self.steer(nearest_node, rand_node)

            if self.is_obstacle_free(new_node):
                near_nodes = self.near(new_node)
                self.choose_parent(near_nodes, nearest_node, new_node)
                self._add_node(new_node)
                self.rewire(new_node, near_nodes)

                if self.reached_goal(new_node):
                    self.path = self.generate_path(new_node)
                    self.goal_reached = True
                    return

    def sample_free(self):
        """Uniform free-space sampling with goal bias. Overridden by RC-RRT*."""
        if self.rng.random() < self.goal_sampling_probability:
            return self.goal
        s = sample_free(self.map, 1, self.rng)[0]
        return Node(s[0], s[1])

    def nearest(self, rand_node):
        """KD-tree nearest node in the tree — O(log N) vs the O(N) linear scan."""
        idx = self.kd_tree.nearest(rand_node.position())
        return self.node_list[idx]

    def near(self, new_node):
        """All tree nodes within the rewiring radius (KD-tree range query)."""
        idxs = self.kd_tree.query_ball(new_node.position(), self.search_radius)
        return [self.node_list[i] for i in idxs]

    def steer(self, from_node, to_node):
        """Step from a tree node toward the sample by at most step_size."""
        theta = math.atan2(to_node.y - from_node.y, to_node.x - from_node.x)
        new_node = Node(round(from_node.x + self.step_size * math.cos(theta)),
                        round(from_node.y + self.step_size * math.sin(theta)))
        new_node.cost = from_node.cost + self.step_size
        new_node.parent = from_node
        return new_node

    def is_obstacle_free(self, node):
        return is_free(self.map, (node.x, node.y))

    def is_collision_free(self, node1, node2):
        """Check the edge between two nodes cell-by-cell (Bresenham)."""
        for point in bresenham((node1.x, node1.y), (node2.x, node2.y)):
            if is_occupied(self.map, point):
                return False
        return True

    def choose_parent(self, near_nodes, nearest_node, new_node):
        """Connect new_node to the near node minimizing total cost from start."""
        min_node = nearest_node
        min_cost = nearest_node.cost + nearest_node.distance_to(new_node)
        for near_node in near_nodes:
            cost = near_node.cost + near_node.distance_to(new_node)
            if cost < min_cost and self.is_collision_free(near_node, new_node):
                min_node = near_node
                min_cost = cost
        new_node.parent = None  # not registered as a child anywhere yet
        self._set_parent(new_node, min_node, min_cost)
        return new_node

    def rewire(self, new_node, near_nodes):
        """Re-parent near nodes through new_node when that lowers their cost,
        propagating the improvement to their subtrees."""
        for near_node in near_nodes:
            cost = new_node.cost + new_node.distance_to(near_node)
            if cost < near_node.cost and self.is_collision_free(new_node, near_node):
                self._set_parent(near_node, new_node, cost)
                self._propagate_cost(near_node)

    def reached_goal(self, node):
        return node.distance_to(self.goal) < self.goal_radius

    def generate_path(self, goal_node):
        path = []
        node = goal_node
        while node is not None:
            path.append((node.x, node.y))
            node = node.parent
        return path[::-1]

    def to_points(self):
        return [node.position() for node in self.node_list]
