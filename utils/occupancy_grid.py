"""Occupancy grid I/O, collision queries, sampling and inflation.

Convention (kept from the original scripts):
  - Grids are 2D numpy arrays indexed as M[row][col].
  - Points are (x, y) == (col, row) tuples.
  - Cell value 1 = free space, 0 = occupied.
"""

import random

import numpy as np
from PIL import Image


def load_occupancy_grid(image_path, threshold=128):
    """Load a binary occupancy grid from an image (white = free, black = occupied)."""
    img = Image.open(image_path).convert('L')
    return (np.asarray(img) > threshold).astype(int)


def is_occupied(M, s):
    """Return True if the point is within bounds and occupied."""
    c, r = s
    if 0 <= r < M.shape[0] and 0 <= c < M.shape[1]:
        return M[r][c] == 0
    return False


def is_free(M, s):
    """Return True if the point is within bounds and free."""
    c, r = s
    if 0 <= r < M.shape[0] and 0 <= c < M.shape[1]:
        return M[r][c] == 1
    return False


def sample_free(M, N=1000, rng=random):
    """Generate N points sampled uniformly at random from the free space of M."""
    rows, cols = M.shape
    free_points = []
    while len(free_points) < N:
        r = rng.randint(0, rows - 1)
        c = rng.randint(0, cols - 1)
        if M[r][c] == 1:
            free_points.append((c, r))
    return free_points


def bresenham(v1, v2):
    """Return the list of grid points along the segment connecting two vertices."""
    x1, y1 = round(v1[0]), round(v1[1])
    x2, y2 = round(v2[0]), round(v2[1])
    points = []
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy

    while True:
        points.append((x1, y1))
        if x1 == x2 and y1 == y2:
            break
        e2 = err * 2
        if e2 > -dy:
            err -= dy
            x1 += sx
        if e2 < dx:
            err += dx
            y1 += sy

    return points


def add_obstacle(M, center, radius=5):
    """Mark a disk of cells around center as occupied (in place)."""
    cx, cy = center
    r0 = max(0, int(cy - radius))
    r1 = min(M.shape[0], int(cy + radius + 1))
    c0 = max(0, int(cx - radius))
    c1 = min(M.shape[1], int(cx + radius + 1))
    for r in range(r0, r1):
        for c in range(c0, c1):
            if (c - cx) ** 2 + (r - cy) ** 2 <= radius ** 2:
                M[r][c] = 0


def inflate_path(M, path, robot_radius=5):
    """Mark the swept volume of a committed path as occupied (in place).

    Used by the multi-robot coordinator so later robots do not plan
    through an earlier robot's committed trajectory.
    """
    if not path:
        return
    for i in range(1, len(path)):
        for point in bresenham(path[i - 1], path[i]):
            add_obstacle(M, point, robot_radius)
