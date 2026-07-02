"""Obstacle corner detection via radial sampling and vector analysis.

For each free-space sample point:

1. Probe ``n_rays`` points on a circle of ``radius`` around the sample.
2. Average the direction vectors toward the occupied probes — this mean
   vector points at the local obstacle mass.
3. Extend the mean vector to the obstacle side and probe two auxiliary
   points offset tangentially by ``distance``. If both tangential probes
   land in free space the obstacle mass ends on both sides — the sample
   sits next to a convex obstacle corner.

Detected corners are deduplicated with a grid-based clustering pass so
that a dense sample set does not yield hundreds of near-identical corner
points (which would dilute the sampling bias of RC-RRT*).
"""

import math

import numpy as np

from utils.occupancy_grid import is_free, is_occupied, sample_free


def sample_radius(center, radius, n=20):
    """n points evenly spaced on a circle of `radius` around `center`."""
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return [(center[0] + radius * math.cos(a), center[1] + radius * math.sin(a))
            for a in angles]


def _obstacle_vector(M, s, circle_points):
    """Mean direction from s toward the occupied probes, or None."""
    vectors = [(p[0] - s[0], p[1] - s[1]) for p in circle_points if is_occupied(M, p)]
    if not vectors:
        return None
    xs, ys = zip(*vectors)
    return (float(np.mean(xs)), float(np.mean(ys)))


def _is_corner(M, s, vector, radius, distance):
    """True if the tips tangential to the obstacle vector are both free."""
    dx = vector[1] * distance / radius
    dy = vector[0] * distance / radius
    p1 = (s[0] + vector[0] + dx, s[1] + vector[1] - dy)
    p2 = (s[0] + vector[0] - dx, s[1] + vector[1] + dy)
    return is_free(M, p1) and is_free(M, p2)


def find_corners(M, samples=None, n_samples=2000, radius=30, n_rays=20,
                 distance=30, cluster_cell=None, rng=None):
    """Detect obstacle corners in occupancy grid M.

    Returns (vectors, corners): the obstacle direction vector and position
    of each detected corner. If `samples` is None, `n_samples` free points
    are drawn uniformly.
    """
    if samples is None:
        samples = sample_free(M, n_samples, rng=rng)

    vectors, corners = [], []
    for s in samples:
        circle = sample_radius(s, radius, n_rays)
        vector = _obstacle_vector(M, s, circle)
        if vector is None:
            continue
        if _is_corner(M, s, vector, radius, distance):
            vectors.append(vector)
            corners.append((float(s[0]), float(s[1])))

    if cluster_cell is None:
        cluster_cell = radius
    return _cluster(vectors, corners, cluster_cell)


def _cluster(vectors, corners, cell):
    """Merge corners falling in the same `cell`-sized grid bucket by
    averaging their positions and vectors."""
    if cell <= 0 or not corners:
        return vectors, corners
    buckets = {}
    for v, c in zip(vectors, corners):
        key = (int(c[0] // cell), int(c[1] // cell))
        buckets.setdefault(key, []).append((v, c))
    merged_vectors, merged_corners = [], []
    for members in buckets.values():
        vs, cs = zip(*members)
        merged_vectors.append(tuple(np.mean(vs, axis=0)))
        merged_corners.append(tuple(np.mean(cs, axis=0)))
    return merged_vectors, merged_corners
