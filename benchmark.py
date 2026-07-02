"""Multi-trial RRT* vs RC-RRT* benchmark with summary chart.

Runs both planners on the same start/goal pairs (a fresh random pair per
trial unless --start/--goal are given), aggregates success rate, planning
time, path length and iterations, and saves a comparison chart + CSV.

    python benchmark.py --map maps/junction.png --trials 20 --seed 7
"""

import argparse
import csv
import os
import random
import time

from corner_detection.radial_detector import detect_corners
from main import CORNER_PARAMS, PLANNER_PARAMS
from planners.rc_rrt_star import RCRRTStar
from planners.rrt_star import RRTStar
from utils.metrics import TrialAggregator
from utils.occupancy_grid import load_occupancy_grid, sample_free
from utils.plotting import benchmark_chart


def main():
    p = argparse.ArgumentParser(description="RRT* vs RC-RRT* benchmark")
    p.add_argument('--map', default='maps/junction.png')
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--start', type=int, nargs=2, metavar=('X', 'Y'))
    p.add_argument('--goal', type=int, nargs=2, metavar=('X', 'Y'))
    p.add_argument('--corner-prob', type=float, default=0.3)
    p.add_argument('--no-corner-filter', action='store_true')
    p.add_argument('--max-iterations', type=int,
                   default=PLANNER_PARAMS['max_iterations'])
    p.add_argument('--seed', type=int)
    p.add_argument('--out-dir', default='results')
    args = p.parse_args()

    rng = random.Random(args.seed) if args.seed is not None else random
    os.makedirs(args.out_dir, exist_ok=True)
    M = load_occupancy_grid(args.map)
    params = dict(PLANNER_PARAMS, max_iterations=args.max_iterations)

    t0 = time.time()
    _, corners = detect_corners(M, rng=rng, **CORNER_PARAMS)
    corner_time = time.time() - t0
    print(f"Corner detection: {len(corners)} corners in {corner_time:.2f} s "
          f"(computed once per map)")

    agg = {k: TrialAggregator(k) for k in ('rrt_star', 'rc_rrt_star')}
    for trial in range(args.trials):
        start = tuple(args.start) if args.start else sample_free(M, 1, rng)[0]
        goal = tuple(args.goal) if args.goal else sample_free(M, 1, rng)[0]
        print(f"Trial {trial + 1}/{args.trials}  start={start} goal={goal}")

        for kind in ('rrt_star', 'rc_rrt_star'):
            if kind == 'rrt_star':
                planner = RRTStar(M, start, goal, **params)
            else:
                planner = RCRRTStar(M, start, goal, corners,
                                    corner_sampling_probability=args.corner_prob,
                                    filter_corners=not args.no_corner_filter,
                                    **params)
            t0 = time.time()
            planner.plan()
            agg[kind].record(time.time() - t0, planner.path,
                             planner.iterations_used)

    summaries = [agg['rrt_star'].summary(), agg['rc_rrt_star'].summary()]
    print()
    for a in agg.values():
        print(a)

    csv_path = os.path.join(args.out_dir, 'benchmark.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    chart_path = benchmark_chart(summaries, os.path.join(args.out_dir, 'benchmark.png'))
    print(f"Saved {csv_path} and {chart_path}")


if __name__ == '__main__':
    main()
