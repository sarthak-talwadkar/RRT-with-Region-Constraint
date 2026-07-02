"""Standalone corner-detection visualizer.

Usage:
    python visualize_corners.py --map maps/junction.png --save corners.png
"""

import argparse
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from corner_detection import find_corners, sample_radius
from utils.occupancy_grid import load_occupancy_grid, sample_free
from utils.visualize import plot_map, plot_points


def main():
    p = argparse.ArgumentParser(description="Visualize radial corner detection")
    p.add_argument('--map', default='maps/junction.png')
    p.add_argument('--n-samples', type=int, default=2000)
    p.add_argument('--radius', type=int, default=30)
    p.add_argument('--radial-rays', type=int, default=20)
    p.add_argument('--distance', type=int, default=30)
    p.add_argument('--seed', type=int)
    p.add_argument('--save', type=str)
    args = p.parse_args()

    if args.save:
        matplotlib.use('Agg')
    rng = np.random.default_rng(args.seed)
    M = load_occupancy_grid(args.map)

    samples = sample_free(M, args.n_samples, rng=rng)
    t0 = time.time()
    vectors, corners = find_corners(M, samples=samples, radius=args.radius,
                                    n_rays=args.radial_rays, distance=args.distance)
    elapsed = time.time() - t0
    print(f"{len(corners)} corners from {args.n_samples} samples in {elapsed:.2f} s")

    fig, ax = plt.subplots(figsize=(10, 7))
    plot_map(M, ax)
    plot_points(samples, ax, color='tab:blue', size=1)
    ring = [q for c in corners for q in sample_radius(c, args.radius, args.radial_rays)]
    plot_points(ring, ax, color='tab:gray', size=0.5)
    tips = [(c[0] + v[0], c[1] + v[1]) for v, c in zip(vectors, corners)]
    plot_points(tips, ax, color='tab:orange', size=4)
    plot_points(corners, ax, color='tab:red', size=10)
    ax.set_title(f"corner detection: {len(corners)} corners in {elapsed:.2f} s")
    ax.axis('off')

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=120, bbox_inches='tight')
        print(f"figure saved to {args.save}")
    else:
        plt.show()


if __name__ == '__main__':
    main()
