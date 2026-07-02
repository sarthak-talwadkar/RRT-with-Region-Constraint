"""Standalone corner-detection visualizer.

Shows the free-space sample set, detected corners, their radial sampling
circles and mean obstruction vectors, and (optionally) the corners kept by
the start-goal relevance filter.

    python visualize_corners.py --map maps/junction.png --radial-rays 20
"""

import argparse
import os
import random
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from corner_detection.radial_detector import (detect_corners,
                                              filter_relevant_corners,
                                              sample_radius)
from utils.occupancy_grid import load_occupancy_grid, sample_free
from utils.plotting import COLORS, plot_map, plot_points, save_figure


def main():
    p = argparse.ArgumentParser(description="Corner detection visualizer")
    p.add_argument('--map', default='maps/junction.png')
    p.add_argument('--samples', type=int, default=2000)
    p.add_argument('--radius', type=int, default=30)
    p.add_argument('--radial-rays', type=int, default=20,
                   help='points sampled on each radial circle')
    p.add_argument('--distance', type=int, default=30,
                   help='tangential probe offset for the corner test')
    p.add_argument('--start', type=int, nargs=2, metavar=('X', 'Y'),
                   help='with --goal, also show the relevance-filtered corners')
    p.add_argument('--goal', type=int, nargs=2, metavar=('X', 'Y'))
    p.add_argument('--seed', type=int)
    p.add_argument('--out-dir', default='results')
    args = p.parse_args()

    rng = random.Random(args.seed) if args.seed is not None else random
    os.makedirs(args.out_dir, exist_ok=True)
    M = load_occupancy_grid(args.map)

    t0 = time.time()
    samples = sample_free(M, args.samples, rng)
    vectors, corners = detect_corners(M, samples=samples, radius=args.radius,
                                      N=args.radial_rays, distance=args.distance)
    elapsed = time.time() - t0
    print(f"{len(corners)} corners from {args.samples} samples in {elapsed:.2f} s")

    fig, ax = plt.subplots(figsize=(11, 7))
    plot_map(ax, M)
    plot_points(ax, samples, '#9ec5f4', size=2, label='free-space samples')
    ring_points = []
    for corner in corners:
        ring_points += sample_radius(corner, args.radius, args.radial_rays)
    plot_points(ax, ring_points, '#c3c2b7', size=0.5)
    vector_tips = [(c[0] + v[0], c[1] + v[1]) for c, v in zip(corners, vectors)]
    plot_points(ax, vector_tips, '#eb6834', size=4, label='obstruction vectors')
    plot_points(ax, corners, COLORS['corner'], size=10, label='corners')

    title = f"Corner detection — {len(corners)} corners, {elapsed:.2f} s"
    if args.start and args.goal:
        kept = filter_relevant_corners(corners, tuple(args.start), tuple(args.goal))
        plot_points(ax, kept, COLORS['goal'], size=16,
                    label=f'relevant to query ({len(kept)})', marker='s')
        title += f" | {len(kept)} inside informed ellipse"
        print(f"Relevance filter kept {len(kept)}/{len(corners)} corners")

    ax.set_title(title, fontsize=10)
    ax.legend(loc='upper right', fontsize=7, framealpha=0.9)
    out = save_figure(fig, os.path.join(args.out_dir, 'corners.png'))
    print(f"Saved {out}")


if __name__ == '__main__':
    main()
