"""Region-Constrained RRT*.

Replaces uniform sampling with a mixture policy: with probability
``corner_sampling_probability`` draw a sample from a 2D Gaussian centered
on a detected obstacle corner; otherwise fall back to the goal-biased
uniform (or informed) sampling of RRT*.

Improvements over the original implementation:

* Corner samples are drawn from N(corner, sigma^2 I) instead of returning
  the exact corner point, so repeated corner draws still add new nodes
  around the bottleneck instead of duplicating one vertex.
* A corner relevance filter keeps only corners inside the ellipse
  { c : d(start, c) + d(c, goal) <= relevance_factor * d(start, goal) },
  so on cluttered maps the corner budget is not diluted across corners
  that cannot lie on a reasonable path.
* Once a first solution exists, corner bias is dropped in favor of
  informed sampling — corners have done their job (finding the homotopy
  class); shrinking the path is what matters afterwards.
"""

import math

from .base_planner import BaseRRT
from utils.occupancy_grid import is_free


class RCRRTStar(BaseRRT):
    def __init__(self, M, start, goal, corner_points,
                 corner_sampling_probability=0.4, corner_sigma=15.0,
                 relevance_factor=1.6, **kwargs):
        super().__init__(M, start, goal, **kwargs)
        self.corner_sampling_probability = corner_sampling_probability
        self.corner_sigma = corner_sigma
        self.corner_points = self._filter_relevant(corner_points, relevance_factor)

    def _filter_relevant(self, corners, relevance_factor):
        """Keep corners whose start-corner-goal detour is bounded relative
        to the straight-line start-goal distance (an ellipse test)."""
        if not corners:
            return []
        d_sg = self.start.dist(self.goal)
        bound = relevance_factor * d_sg + 2.0 * self.step_size
        relevant = []
        for c in corners:
            d = (math.hypot(c[0] - self.start.x, c[1] - self.start.y) +
                 math.hypot(c[0] - self.goal.x, c[1] - self.goal.y))
            if d <= bound:
                relevant.append(c)
        # never filter down to nothing: fall back to the full corner set
        return relevant if relevant else list(corners)

    def sample(self):
        if self.rng.random() < self.goal_sampling_probability and not self.goal_reached:
            return self.goal.point()
        if self.goal_reached and self.informed:
            return self._sample_informed()
        if self.corner_points and self.rng.random() < self.corner_sampling_probability:
            return self._sample_near_corner()
        return self._sample_uniform()

    def _sample_near_corner(self):
        for _ in range(10):
            c = self.corner_points[self.rng.integers(0, len(self.corner_points))]
            x = c[0] + self.rng.normal(0.0, self.corner_sigma)
            y = c[1] + self.rng.normal(0.0, self.corner_sigma)
            if is_free(self.map, (x, y)):
                return (x, y)
        return self._sample_uniform()
