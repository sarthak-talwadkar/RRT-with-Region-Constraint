"""Obstacle-corner detection via radial sampling and vector analysis.

For each candidate free-space point s (drawn uniformly from the map):
  1. Sample N points on a circle of `radius` around s.
  2. Average the vectors from s to the *occupied* circle points. This mean
     "obstruction vector" points from s toward the local obstacle mass.
  3. Extend from s along the obstruction vector and probe two auxiliary
     points offset tangentially (perpendicular) by `distance` on either side.
     If both tangential probes land in free space, the obstacle boundary
     falls away on both sides of the obstruction direction — the point is
     adjacent to a convex obstacle corner. A flat wall face would occlude at
     least one of the probes.

The `filter_relevant_corners` post-filter is the region-constraint
improvement: it keeps only corners inside an ellipse whose foci are the
start and goal (the informed set), so the sampling bias is not diluted by
corners that cannot influence the current query.
"""

import math
import statistics

import numpy as np

from utils.occupancy_grid import is_free, is_occupied, sample_free


def sample_radius(center, radius, N=20):
    """Sample N points on a circle of given radius around a point."""
    radians = np.linspace(0, 2 * np.pi, N)
    points = []
    for angle in radians:
        x = round(center[0] + radius * math.cos(angle))
        y = round(center[1] + radius * math.sin(angle))
        points.append((x, y))
    return points


def form_vector(M, s, points):
    """Mean vector from s to the occupied points of its radial sample, or None."""
    radial_vectors = []
    for p in points:
        if is_occupied(M, p):
            radial_vectors.append((p[0] - s[0], p[1] - s[1]))
    if radial_vectors:
        x, y = zip(*radial_vectors)
        return (statistics.mean(x), statistics.mean(y))
    return None


def is_corner(M, center, vector, radius, distance):
    """Return whether a point with the given obstruction vector sits at a corner."""
    # probe tangentially (perpendicular to the obstruction vector) on both sides
    dx = vector[1] * distance / radius
    dy = vector[0] * distance / radius
    px1 = round(center[0] + vector[0] + dx)
    py1 = round(center[1] + vector[1] - dy)
    px2 = round(center[0] + vector[0] - dx)
    py2 = round(center[1] + vector[1] + dy)
    # a corner has free space on both tangential sides of the obstruction
    return is_free(M, (px1, py1)) and is_free(M, (px2, py2))


def detect_corners(M, samples=None, n_samples=2000, radius=30, N=20, distance=30, rng=None):
    """Find obstacle corner points from a free-space sample set.

    Returns (vectors, corner_points): the mean obstruction vector and
    position of every sample classified as a corner.
    """
    if samples is None:
        import random
        samples = sample_free(M, n_samples, rng or random)
    vectors = []
    corner_points = []
    for s in samples:
        points = sample_radius(s, radius, N)
        vector = form_vector(M, s, points)
        if vector is None:
            continue
        if is_corner(M, s, vector, radius, distance):
            vectors.append(vector)
            corner_points.append(s)
    return vectors, corner_points


def filter_relevant_corners(corners, start, goal, ratio=1.5, min_margin=100.0):
    """Keep only corners relevant to the start-goal query (region constraint).

    A corner c is kept if dist(start, c) + dist(c, goal) <= max(ratio * d, d + 2*min_margin)
    where d = dist(start, goal). Geometrically this is an ellipse with foci
    at start and goal — the same informed set used by Informed RRT*: any
    path passing through a point outside this ellipse is necessarily longer
    than ratio * d, so corners outside it are very unlikely to lie on a
    good path and only dilute the corner-sampling budget.

    `min_margin` keeps the ellipse from collapsing when start and goal are
    close together.
    """
    sx, sy = start
    gx, gy = goal
    d = math.hypot(gx - sx, gy - sy)
    bound = max(ratio * d, d + 2.0 * min_margin)
    kept = []
    for c in corners:
        detour = math.hypot(c[0] - sx, c[1] - sy) + math.hypot(gx - c[0], gy - c[1])
        if detour <= bound:
            kept.append(c)
    return kept
