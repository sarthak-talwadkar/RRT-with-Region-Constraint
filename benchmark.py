"""Multi-trial performance comparison of RRT* vs RC-RRT*.

Runs both planners on the same start/goal pairs over many trials and
reports success rate, mean planning time and mean path length. Corners
are detected once per map (the pre-processing cost is reported
separately, as it is shared across queries on the same map).

Usage:
    python benchmark.py --map maps/junction.png --trials 20 --save bench.png
"""

import argparse
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from corner_detection import find_corners
from planners import RRTStar, RCRRTStar
from utils.metrics import TrialStats
from utils.occupancy_grid import load_occupancy_grid, sample_free


def parse_args():
    p = argparse.ArgumentParser(description="RRT* vs RC-RRT* benchmark")
    p.add_argument('--map', default='maps/junction.png')
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--iterations', type=int, default=10000)
    p.add_argument('--step-size', type=float, default=30.0)
    p.add_argument('--goal-radius', type=float, default=30.0)
    p.add_argument('--optimize', action='store_true',
                   help='run all iterations with informed sampling after first solution')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--save', type=str, help='save a comparison boxplot to this file')
    return p.parse_args()


def main():
    args = parse_args()
    if args.save:
        matplotlib.use('Agg')
    rng = np.random.default_rng(args.seed)
    M = load_occupancy_grid(args.map)

    t0 = time.time()
    _, corners = find_corners(M, rng=rng)
    preprocessing_time = time.time() - t0
    print(f"pre-processing (corner detection): {preprocessing_time:.2f} s, "
          f"{len(corners)} corners\n")

    stats = {'rrt_star': TrialStats('RRT*'), 'rc_rrt_star': TrialStats('RC-RRT*')}
    common = dict(step_size=args.step_size, goal_radius=args.goal_radius,
                  max_iterations=args.iterations,
                  stop_on_first_solution=not args.optimize)

    for trial in range(args.trials):
        start = sample_free(M, 1, rng=rng)[0]
        goal = sample_free(M, 1, rng=rng)[0]
        print(f"trial {trial + 1}/{args.trials}  start {start}  goal {goal}")

        for name, cls in (('rrt_star', RRTStar), ('rc_rrt_star', RCRRTStar)):
            planner_args = (M, start, goal, corners) if name == 'rc_rrt_star' else (M, start, goal)
            planner = cls(*planner_args, rng=np.random.default_rng(args.seed + trial), **common)
            t0 = time.time()
            path = planner.plan()
            stats[name].record(time.time() - t0, path, planner.iterations_used)

    print()
    for s in stats.values():
        print(s)

    if args.save:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        labels = [s.name for s in stats.values()]
        axes[0].boxplot([s.times for s in stats.values()], tick_labels=labels)
        axes[0].set_ylabel('planning time (s)')
        axes[1].boxplot([s.lengths for s in stats.values()], tick_labels=labels)
        axes[1].set_ylabel('path length (px)')
        fig.suptitle(f"{args.map} — {args.trials} trials, {args.iterations} iterations")
        fig.tight_layout()
        fig.savefig(args.save, dpi=120)
        print(f"\nfigure saved to {args.save}")


if __name__ == '__main__':
    main()
