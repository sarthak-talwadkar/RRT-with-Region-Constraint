"""Incremental KD-tree for nearest-neighbor and range queries over a growing point set.

scipy's KDTree is static, so this wrapper rebuilds the tree every
`rebuild_every` insertions and keeps the not-yet-indexed tail of points in a
plain list that is scanned linearly. Queries therefore stay exact at all
times while the O(N log N) rebuild cost is amortized over many insertions —
this is the "rebuild every K insertions" strategy described in the README,
without the query-accuracy degradation between rebuilds.
"""

import numpy as np
from scipy.spatial import KDTree


class IncrementalKDTree:
    def __init__(self, rebuild_every=100):
        self.rebuild_every = rebuild_every
        self.points = []          # all inserted points, in insertion order
        self._tree = None         # KDTree over points[:_tree_size]
        self._tree_size = 0

    def __len__(self):
        return len(self.points)

    def add(self, point):
        """Insert a point; rebuilds the tree once the pending tail grows too long."""
        self.points.append(point)
        if len(self.points) - self._tree_size >= self.rebuild_every:
            self._rebuild()

    def _rebuild(self):
        self._tree = KDTree(np.asarray(self.points))
        self._tree_size = len(self.points)

    def nearest(self, query):
        """Return the index of the nearest inserted point to `query`."""
        best_idx = -1
        best_dist = float('inf')
        if self._tree is not None:
            dist, idx = self._tree.query(query, k=1)
            best_dist, best_idx = dist, int(idx)
        # linear scan over the pending (un-indexed) tail
        qx, qy = query
        for i in range(self._tree_size, len(self.points)):
            px, py = self.points[i]
            d = ((px - qx) ** 2 + (py - qy) ** 2) ** 0.5
            if d < best_dist:
                best_dist, best_idx = d, i
        return best_idx

    def query_ball(self, query, radius):
        """Return indices of all inserted points within `radius` of `query`."""
        idxs = []
        if self._tree is not None:
            idxs = [int(i) for i in self._tree.query_ball_point(query, radius)]
        qx, qy = query
        r2 = radius ** 2
        for i in range(self._tree_size, len(self.points)):
            px, py = self.points[i]
            if (px - qx) ** 2 + (py - qy) ** 2 <= r2:
                idxs.append(i)
        return idxs
