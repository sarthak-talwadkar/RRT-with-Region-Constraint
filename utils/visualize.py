"""Shared plotting helpers for maps, trees, paths and point sets."""

import numpy as np


def plot_map(M, ax):
    ax.imshow(np.asarray(M), cmap='gray', origin='upper')


def plot_tree(tree, ax, color='tab:brown', node_size=2):
    """Plot RRT* tree edges and nodes. `tree` is a list of Node objects."""
    if not tree:
        return
    segments_x, segments_y = [], []
    for node in tree:
        if node.parent is not None:
            segments_x += [node.x, node.parent.x, None]
            segments_y += [node.y, node.parent.y, None]
    ax.plot(segments_x, segments_y, color=color, linewidth=0.5, alpha=0.5)
    ax.scatter([n.x for n in tree], [n.y for n in tree], s=node_size, color=color)


def plot_path(path, ax, color='tab:blue', size=2):
    if not path:
        return
    xs, ys = zip(*path)
    ax.plot(xs, ys, marker='o', markersize=size, color=color, linewidth=1.5)


def plot_points(points, ax, color='tab:orange', size=4):
    if not points:
        return
    xs, ys = zip(*points)
    ax.scatter(xs, ys, marker='o', s=size, color=color, alpha=0.7)
