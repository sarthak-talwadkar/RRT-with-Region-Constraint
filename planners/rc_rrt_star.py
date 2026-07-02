"""Region-Constrained RRT*: RRT* with corner-biased sampling.

Sampling mixture per iteration:
  - with probability goal_sampling_probability: the goal
  - with probability corner_sampling_probability: a Gaussian sample around a
    detected obstacle corner (sigma = corner_sigma)
  - otherwise: uniform free-space sample

If `filter_corners` is enabled (default), the corner list is pre-filtered to
the informed ellipse around the start-goal pair (see
corner_detection.filter_relevant_corners) so the corner budget is spent only
on corners that can actually influence this query — this is the corner
relevance filter proposed in the README's results discussion.
"""

from corner_detection.radial_detector import filter_relevant_corners
from utils.occupancy_grid import is_free, sample_free

from .base_planner import BaseRRTPlanner, Node


class RCRRTStar(BaseRRTPlanner):
    def __init__(self, M, start, goal, corner_points, step_size=20.0,
                 search_radius=50.0, goal_radius=30.0,
                 goal_sampling_probability=0.1, max_iterations=5000,
                 corner_sampling_probability=0.4, corner_sigma=15.0,
                 filter_corners=True, filter_ratio=1.5, **kwargs):
        super().__init__(M, start, goal, step_size, search_radius, goal_radius,
                         goal_sampling_probability, max_iterations, **kwargs)
        self.all_corner_points = list(corner_points)
        if filter_corners and corner_points:
            self.corner_points = filter_relevant_corners(
                corner_points, start, goal, ratio=filter_ratio)
        else:
            self.corner_points = list(corner_points)
        self.corner_sampling_probability = corner_sampling_probability
        self.corner_sigma = corner_sigma

    def sample_free(self):
        p = self.rng.random()
        if p < self.goal_sampling_probability:
            return self.goal
        if (p < self.goal_sampling_probability + self.corner_sampling_probability
                and self.corner_points):
            return self._sample_near_corner()
        s = sample_free(self.map, 1, self.rng)[0]
        return Node(s[0], s[1])

    def _sample_near_corner(self, max_tries=10):
        """Draw from N(corner, sigma^2 I), rejecting samples in collision."""
        for _ in range(max_tries):
            cx, cy = self.rng.choice(self.corner_points)
            x = round(self.rng.gauss(cx, self.corner_sigma))
            y = round(self.rng.gauss(cy, self.corner_sigma))
            if is_free(self.map, (x, y)):
                return Node(x, y)
        # fall back to the corner itself (corners are free-space points)
        cx, cy = self.rng.choice(self.corner_points)
        return Node(cx, cy)
