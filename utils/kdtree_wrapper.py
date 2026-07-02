"""Incremental KD-tree for nearest-neighbor and range queries.

scipy's cKDTree is static, so this wrapper rebuilds the tree every
``rebuild_every`` insertions and linearly scans the small buffer of
points added since the last rebuild. Queries stay O(log N + K) where
K = rebuild_every, instead of the O(N) linear scan of naive RRT*.
"""

import numpy as np
from scipy.spatial import cKDTree


class IncrementalKDTree:
    def __init__(self, rebuild_every=64):
        self.rebuild_every = rebuild_every
        self._points = []          # all points, index-aligned with caller's node list
        self._tree = None          # cKDTree over points[:_tree_size]
        self._tree_size = 0

    def __len__(self):
        return len(self._points)

    def add(self, point):
        """Insert a point; returns its index."""
        self._points.append((float(point[0]), float(point[1])))
        if len(self._points) - self._tree_size >= self.rebuild_every:
            self._rebuild()
        return len(self._points) - 1

    def _rebuild(self):
        self._tree = cKDTree(np.asarray(self._points))
        self._tree_size = len(self._points)

    def nearest(self, point):
        """Index of the nearest inserted point to `point`."""
        best_idx, best_d = -1, np.inf
        if self._tree is not None:
            d, i = self._tree.query(point)
            best_idx, best_d = int(i), float(d)
        # Linear scan over the not-yet-indexed tail buffer
        for j in range(self._tree_size, len(self._points)):
            px, py = self._points[j]
            d = ((px - point[0]) ** 2 + (py - point[1]) ** 2) ** 0.5
            if d < best_d:
                best_idx, best_d = j, d
        return best_idx

    def within(self, point, radius):
        """Indices of all inserted points within `radius` of `point`."""
        idxs = []
        if self._tree is not None:
            idxs = [int(i) for i in self._tree.query_ball_point(point, radius)]
        r2 = radius * radius
        for j in range(self._tree_size, len(self._points)):
            px, py = self._points[j]
            if (px - point[0]) ** 2 + (py - point[1]) ** 2 <= r2:
                idxs.append(j)
        return idxs

    def rebuild_from(self, points):
        """Reset the structure to exactly `points` (used after tree pruning)."""
        self._points = [(float(p[0]), float(p[1])) for p in points]
        self._tree = None
        self._tree_size = 0
        if self._points:
            self._rebuild()
