"""Occupancy grid I/O, collision checking, sampling and inflation.

Convention: the grid ``M`` is a 2D numpy array indexed as ``M[row][col]``
where 1 = free and 0 = occupied. Points are ``(x, y)`` tuples with
``x = col`` and ``y = row`` (matplotlib image convention).
"""

import numpy as np
from PIL import Image


def load_occupancy_grid(image_path, threshold=128):
    """Load a grayscale image and threshold it into a binary occupancy grid."""
    img = Image.open(image_path).convert('L')
    return (np.asarray(img) > threshold).astype(np.uint8)


def is_free(M, s):
    """Return True if point s=(x, y) is inside the map and in free space."""
    x, y = int(round(s[0])), int(round(s[1]))
    if 0 <= y < M.shape[0] and 0 <= x < M.shape[1]:
        return M[y][x] == 1
    return False


def is_occupied(M, s):
    """Return True if point s=(x, y) is inside the map and occupied."""
    x, y = int(round(s[0])), int(round(s[1]))
    if 0 <= y < M.shape[0] and 0 <= x < M.shape[1]:
        return M[y][x] == 0
    return False


def free_cells(M):
    """Return an (n, 2) array of (x, y) coordinates of all free cells."""
    rows, cols = np.nonzero(M)
    return np.column_stack((cols, rows))


def sample_free(M, n=1, rng=None):
    """Sample n points uniformly at random from the free space of M.

    Vectorized: draws directly from the set of free cells instead of
    rejection sampling, so cost is independent of obstacle density.
    """
    rng = rng or np.random.default_rng()
    cells = free_cells(M)
    if len(cells) == 0:
        raise ValueError("Occupancy grid has no free space to sample from.")
    idx = rng.integers(0, len(cells), size=n)
    return [tuple(map(int, cells[i])) for i in idx]


def bresenham(v1, v2):
    """List of integer grid points along the segment from v1 to v2."""
    x1, y1 = int(round(v1[0])), int(round(v1[1]))
    x2, y2 = int(round(v2[0])), int(round(v2[1]))
    points = []
    dx, dy = abs(x2 - x1), abs(y2 - y1)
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


def segment_free(M, p1, p2):
    """Return True if every grid cell along the segment p1-p2 is free."""
    return all(is_free(M, p) for p in bresenham(p1, p2))


def inflate_obstacles(M, radius):
    """Grow obstacles by `radius` cells (accounts for robot footprint)."""
    if radius <= 0:
        return M.copy()
    from scipy.ndimage import binary_erosion
    structure = _disk(radius)
    return binary_erosion(M.astype(bool), structure=structure).astype(np.uint8)


def inflate_path(M, path, radius):
    """Mark all cells within `radius` of a path as occupied, in place.

    Used by the multi-robot coordinator to treat a committed path as an
    obstacle for lower-priority robots.
    """
    if not path:
        return M
    mask = np.zeros_like(M, dtype=bool)
    for i in range(len(path) - 1):
        for x, y in bresenham(path[i], path[i + 1]):
            if 0 <= y < M.shape[0] and 0 <= x < M.shape[1]:
                mask[y][x] = True
    if radius > 0:
        from scipy.ndimage import binary_dilation
        mask = binary_dilation(mask, structure=_disk(radius))
    M[mask] = 0
    return M


def _disk(radius):
    """Boolean disk structuring element of the given radius."""
    r = int(radius)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= r ** 2
