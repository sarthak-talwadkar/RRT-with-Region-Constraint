"""Main entry point: single-robot comparison, dynamic obstacles, multi-robot.

Examples:
    # RRT* vs RC-RRT* comparison over trials
    python main.py --map maps/junction.png --trials 5 --planner both

    # explicit endpoints
    python main.py --map maps/junction.png --start 200 200 --goal 2100 1300

    # dynamic obstacle replanning
    python main.py --map maps/shapes.png --dynamic-obstacles --n-dynamic 3

    # multi-robot planning
    python main.py --map maps/junction.png --multi-robot \
        --starts "200,200 200,400 200,600" --goals "2100,1300 2100,1100 2100,900"
"""

import argparse
import os
import random
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from corner_detection.radial_detector import detect_corners, filter_relevant_corners
from dynamic.replanner import simulate_navigation
from multi_robot.coordinator import plan_multi_robot
from planners.rc_rrt_star import RCRRTStar
from planners.rrt_star import RRTStar
from utils.metrics import TrialAggregator, calculate_path_length
from utils.occupancy_grid import is_free, load_occupancy_grid, sample_free
from utils.plotting import (COLORS, PLANNER_LABELS, plot_map, plot_path,
                            plot_planner_result, plot_points, plot_start_goal,
                            save_figure)

PLANNER_PARAMS = dict(step_size=30.0, search_radius=50.0, goal_radius=30.0,
                      goal_sampling_probability=0.1, max_iterations=20000)
CORNER_PARAMS = dict(n_samples=2000, radius=30, N=20, distance=30)


def parse_point(text):
    return tuple(int(v) for v in text.replace(',', ' ').split())


def parse_point_list(text):
    return [parse_point(tok) for tok in text.split()]


def pick_endpoints(M, args, rng):
    start = tuple(args.start) if args.start else sample_free(M, 1, rng)[0]
    goal = tuple(args.goal) if args.goal else sample_free(M, 1, rng)[0]
    if not is_free(M, start) or not is_free(M, goal):
        raise SystemExit(f"start {start} or goal {goal} is not in free space")
    return start, goal


def run_comparison(M, start, goal, args, rng, out_dir):
    """Run RRT* and/or RC-RRT* over multiple trials and plot the best of each."""
    run_rrt = args.planner in ('rrt_star', 'both')
    run_rc = args.planner in ('rc_rrt_star', 'both')
    agg = {k: TrialAggregator(k) for k in ('rrt_star', 'rc_rrt_star')}
    best = {}

    corners, corner_time = None, 0.0
    if run_rc:
        t0 = time.time()
        _, corners = detect_corners(M, rng=rng, **CORNER_PARAMS)
        corner_time = time.time() - t0
        kept = filter_relevant_corners(corners, start, goal)
        print(f"Corner detection: {len(corners)} corners in {corner_time:.2f} s "
              f"({len(kept)} inside the start-goal informed ellipse)")

    for trial in range(args.trials):
        print(f"Trial {trial + 1}/{args.trials}")
        runs = []
        if run_rrt:
            runs.append(('rrt_star', RRTStar(M, start, goal, **PLANNER_PARAMS)))
        if run_rc:
            runs.append(('rc_rrt_star', RCRRTStar(
                M, start, goal, corners,
                corner_sampling_probability=args.corner_prob,
                filter_corners=not args.no_corner_filter, **PLANNER_PARAMS)))
        for kind, planner in runs:
            t0 = time.time()
            planner.plan()
            elapsed = time.time() - t0
            agg[kind].record(elapsed, planner.path, planner.iterations_used)
            if planner.path:
                length = calculate_path_length(planner.path)
                if kind not in best or length < best[kind][1]:
                    best[kind] = (planner, length, elapsed)
                print(f"  {PLANNER_LABELS[kind]:8s} time {elapsed:6.2f} s  "
                      f"length {length:8.1f} px  iters {planner.iterations_used}")
            else:
                print(f"  {PLANNER_LABELS[kind]:8s} FAILED after {elapsed:.2f} s")

    for kind in ('rrt_star', 'rc_rrt_star'):
        if agg[kind].trials:
            print(agg[kind])
    if run_rc:
        print(f"Corner pre-processing (once per map): {corner_time:.2f} s")

    kinds = [k for k in best]
    if kinds:
        fig, axes = plt.subplots(1, len(kinds), figsize=(8 * len(kinds), 6))
        axes = [axes] if len(kinds) == 1 else list(axes)
        for ax, kind in zip(axes, kinds):
            planner, length, elapsed = best[kind]
            shown_corners = getattr(planner, 'corner_points', None)
            plot_planner_result(ax, planner, kind, corners=shown_corners,
                                title=f"{PLANNER_LABELS[kind]} — best of {args.trials}: "
                                      f"{elapsed:.2f} s, {length:.0f} px")
        out = save_figure(fig, os.path.join(out_dir, 'comparison.png'))
        print(f"Saved {out}")


def run_dynamic(M, start, goal, args, rng, out_dir):
    """Plan, then navigate while dynamic obstacles appear on the path."""
    corners = None
    if args.planner in ('rc_rrt_star', 'both'):
        _, corners = detect_corners(M, rng=rng, **CORNER_PARAMS)
        planner = RCRRTStar(M.copy(), start, goal, corners, **PLANNER_PARAMS)
        kind = 'rc_rrt_star'
    else:
        planner = RRTStar(M.copy(), start, goal, **PLANNER_PARAMS)
        kind = 'rrt_star'

    planner.plan()
    if not planner.path:
        raise SystemExit("no initial path found; try more iterations")
    print(f"Initial path: {calculate_path_length(planner.path):.1f} px, "
          f"{planner.iterations_used} iterations")

    history = simulate_navigation(planner, n_dynamic=args.n_dynamic, rng=rng)
    print(f"Goal reached: {history['reached_goal']} | replans: {history['replans']} | "
          f"mean replan time: "
          f"{(sum(history['replan_times']) / len(history['replan_times'])) if history['replan_times'] else 0:.2f} s")

    fig, ax = plt.subplots(figsize=(10, 7))
    plot_map(ax, planner.map)
    for old_path in history['paths'][:-1]:
        plot_path(ax, old_path, COLORS['tree'], linewidth=1.2, alpha=0.8,
                  linestyle='--')
    plot_path(ax, history['paths'][-1], COLORS[kind], label='final path')
    plot_path(ax, history['robot'].trajectory, COLORS['start'], linewidth=1.5,
              alpha=0.9, linestyle=':')
    plot_points(ax, history['obstacles'], COLORS['obstacle'], size=60,
                label='dynamic obstacles', marker='X')
    plot_start_goal(ax, start, goal)
    ax.set_title(f"Dynamic replanning ({PLANNER_LABELS[kind]}) — "
                 f"{history['replans']} replans, goal reached: {history['reached_goal']}",
                 fontsize=10)
    ax.legend(loc='upper right', fontsize=7, framealpha=0.9)
    out = save_figure(fig, os.path.join(out_dir, 'dynamic_replanning.png'))
    print(f"Saved {out}")


def run_multi_robot(M, args, rng, out_dir):
    starts = parse_point_list(args.starts)
    goals = parse_point_list(args.goals)
    planner_kind = 'rc_rrt_star' if args.planner in ('rc_rrt_star', 'both') else 'rrt_star'
    paths, planners = plan_multi_robot(
        starts, goals, M, planner=planner_kind,
        robot_radius=args.robot_radius,
        planner_kwargs=PLANNER_PARAMS)

    fig, ax = plt.subplots(figsize=(10, 7))
    plot_map(ax, M)
    # robot identity keeps a fixed categorical color per robot index
    robot_colors = ['#2a78d6', '#eb6834', '#1baf7a', '#4a3aa7', '#e34948',
                    '#eda100', '#e87ba4', '#008300']
    for i, (path, start, goal) in enumerate(zip(paths, starts, goals)):
        color = robot_colors[i % len(robot_colors)]
        if path:
            print(f"Robot {i}: path length {calculate_path_length(path):.1f} px")
            plot_path(ax, path, color, label=f'robot {i}')
        else:
            print(f"Robot {i}: FAILED")
        plot_points(ax, [start], color, size=70, marker='o')
        plot_points(ax, [goal], color, size=90, marker='*')
    ax.set_title(f"Multi-robot planning ({PLANNER_LABELS[planner_kind]}, "
                 f"{len(starts)} robots)", fontsize=10)
    ax.legend(loc='upper right', fontsize=7, framealpha=0.9)
    out = save_figure(fig, os.path.join(out_dir, 'multi_robot.png'))
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser(description="RRT* / RC-RRT* planning demos")
    p.add_argument('--map', default='maps/junction.png')
    p.add_argument('--start', type=int, nargs=2, metavar=('X', 'Y'))
    p.add_argument('--goal', type=int, nargs=2, metavar=('X', 'Y'))
    p.add_argument('--planner', choices=['rrt_star', 'rc_rrt_star', 'both'],
                   default='both')
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--corner-prob', type=float, default=0.3,
                   help='probability of sampling near a corner in RC-RRT*')
    p.add_argument('--no-corner-filter', action='store_true',
                   help='disable the start-goal ellipse corner relevance filter')
    p.add_argument('--dynamic-obstacles', action='store_true')
    p.add_argument('--n-dynamic', type=int, default=3)
    p.add_argument('--multi-robot', action='store_true')
    p.add_argument('--starts', help='e.g. "10,10 20,20 30,30"')
    p.add_argument('--goals', help='e.g. "190,190 180,180 170,170"')
    p.add_argument('--robot-radius', type=int, default=8)
    p.add_argument('--seed', type=int)
    p.add_argument('--out-dir', default='results')
    args = p.parse_args()

    rng = random.Random(args.seed) if args.seed is not None else random
    os.makedirs(args.out_dir, exist_ok=True)
    M = load_occupancy_grid(args.map)
    print(f"Loaded {args.map}: {M.shape[1]}x{M.shape[0]}, "
          f"{(M == 1).mean():.0%} free space")

    if args.multi_robot:
        if not args.starts or not args.goals:
            raise SystemExit("--multi-robot requires --starts and --goals")
        run_multi_robot(M, args, rng, args.out_dir)
    else:
        start, goal = pick_endpoints(M, args, rng)
        print(f"start={start} goal={goal}")
        if args.dynamic_obstacles:
            run_dynamic(M, start, goal, args, rng, args.out_dir)
        else:
            run_comparison(M, start, goal, args, rng, args.out_dir)


if __name__ == '__main__':
    main()
