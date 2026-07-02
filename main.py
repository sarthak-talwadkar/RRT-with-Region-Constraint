"""Main entry point: single-robot comparison, dynamic obstacles, multi-robot.

Examples:
    python main.py --map maps/junction.png --planner both --save out.png
    python main.py --map maps/junction.png --dynamic-obstacles --n-dynamic 3
    python main.py --map maps/shapes.png --multi-robot \
        --starts "100,100 200,200" --goals "1700,1500 1600,1400"
"""

import argparse
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from corner_detection import find_corners
from dynamic import DynamicReplanner
from multi_robot import plan_multi_robot
from planners import RRTStar, RCRRTStar
from utils.metrics import path_length
from utils.occupancy_grid import load_occupancy_grid, sample_free
from utils.visualize import plot_map, plot_path, plot_points, plot_tree


def parse_args():
    p = argparse.ArgumentParser(description="RRT* / RC-RRT* path planning")
    p.add_argument('--map', default='maps/junction.png')
    p.add_argument('--start', nargs=2, type=int, metavar=('X', 'Y'))
    p.add_argument('--goal', nargs=2, type=int, metavar=('X', 'Y'))
    p.add_argument('--planner', choices=['rrt_star', 'rc_rrt_star', 'both'], default='both')
    p.add_argument('--iterations', type=int, default=10000)
    p.add_argument('--step-size', type=float, default=30.0)
    p.add_argument('--goal-radius', type=float, default=30.0)
    p.add_argument('--optimize', action='store_true',
                   help='keep improving the path after the first solution (informed sampling)')
    p.add_argument('--dynamic-obstacles', action='store_true')
    p.add_argument('--n-dynamic', type=int, default=3)
    p.add_argument('--multi-robot', action='store_true')
    p.add_argument('--starts', type=str, help='e.g. "10,10 20,20 30,30"')
    p.add_argument('--goals', type=str, help='e.g. "190,190 180,180 170,170"')
    p.add_argument('--robot-radius', type=int, default=10)
    p.add_argument('--seed', type=int)
    p.add_argument('--save', type=str, help='save the figure to this file instead of showing it')
    return p.parse_args()


def parse_point_list(s):
    return [tuple(int(v) for v in tok.split(',')) for tok in s.split()]


def make_planner(kind, M, start, goal, corners, args, rng):
    kwargs = dict(step_size=args.step_size, goal_radius=args.goal_radius,
                  max_iterations=args.iterations, rng=rng,
                  stop_on_first_solution=not args.optimize)
    if kind == 'rc_rrt_star':
        return RCRRTStar(M, start, goal, corners, **kwargs)
    return RRTStar(M, start, goal, **kwargs)


def run_single(args, M, start, goal, rng):
    kinds = ['rrt_star', 'rc_rrt_star'] if args.planner == 'both' else [args.planner]

    corners = []
    if 'rc_rrt_star' in kinds:
        t0 = time.time()
        _, corners = find_corners(M, rng=rng)
        print(f"corner detection: {len(corners)} corners in {time.time() - t0:.2f} s")

    fig, axes = plt.subplots(1, len(kinds), figsize=(8 * len(kinds), 6), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        planner = make_planner(kind, M, start, goal, corners, args, rng)
        t0 = time.time()
        path = planner.plan()
        elapsed = time.time() - t0
        length = path_length(path) if path else float('nan')
        print(f"{kind:<12} time {elapsed:.2f} s  length {length:.1f} px  "
              f"iters {planner.iterations_used}  nodes {len(planner.node_list)}")

        plot_map(M, ax)
        if kind == 'rc_rrt_star':
            plot_points(planner.corner_points, ax, color='tab:red', size=8)
        plot_tree(planner.node_list, ax)
        plot_path(path, ax)
        plot_points([start, goal], ax, color='tab:green', size=40)
        ax.set_title(f"{kind}: {elapsed:.2f} s, {length:.1f} px")
        ax.axis('off')
    return fig


def run_dynamic(args, M, start, goal, rng):
    corners = []
    if args.planner in ('rc_rrt_star', 'both'):
        _, corners = find_corners(M, rng=rng)
        planner = make_planner('rc_rrt_star', M, start, goal, corners, args, rng)
    else:
        planner = make_planner('rrt_star', M, start, goal, corners, args, rng)

    planner.plan()
    sim = DynamicReplanner(planner, max_obstacles=args.n_dynamic, rng=rng)
    reached = sim.run()
    print(f"goal reached: {reached}  replans: {sim.replan_count}  "
          f"obstacles: {len(sim.obstacles)}  pruned nodes: {sim.pruned_nodes}")

    fig, ax = plt.subplots(figsize=(10, 7))
    plot_map(M, ax)
    plot_tree(planner.node_list, ax)
    for old_path in sim.path_history[:-1]:
        plot_path(old_path, ax, color='tab:cyan', size=1)
    if sim.path_history:
        plot_path(sim.path_history[-1], ax)
    plot_points(sim.obstacles, ax, color='tab:red', size=40)
    plot_points([start, goal], ax, color='tab:green', size=40)
    ax.set_title(f"dynamic replanning: reached={reached}, replans={sim.replan_count}")
    ax.axis('off')
    return fig


def run_multi(args, M, rng):
    if not args.starts or not args.goals:
        starts = sample_free(M, 3, rng=rng)
        goals = sample_free(M, 3, rng=rng)
    else:
        starts = parse_point_list(args.starts)
        goals = parse_point_list(args.goals)

    planner_kind = 'rrt_star' if args.planner == 'rrt_star' else 'rc_rrt_star'
    paths, _ = plan_multi_robot(
        M, starts, goals, planner=planner_kind, robot_radius=args.robot_radius,
        rng=rng, step_size=args.step_size, goal_radius=args.goal_radius,
        max_iterations=args.iterations)

    fig, ax = plt.subplots(figsize=(10, 7))
    plot_map(M, ax)
    colors = plt.cm.tab10.colors
    for i, (path, s, g) in enumerate(zip(paths, starts, goals)):
        status = f"{path_length(path):.0f} px" if path else "FAILED"
        print(f"robot {i}: {s} -> {g}  {status}")
        plot_path(path, ax, color=colors[i % 10])
        plot_points([s, g], ax, color=colors[i % 10], size=40)
    ax.set_title(f"multi-robot ({planner_kind}), {len(starts)} robots")
    ax.axis('off')
    return fig


def main():
    args = parse_args()
    if args.save:
        matplotlib.use('Agg')
    rng = np.random.default_rng(args.seed)

    M = load_occupancy_grid(args.map)
    start = tuple(args.start) if args.start else sample_free(M, 1, rng=rng)[0]
    goal = tuple(args.goal) if args.goal else sample_free(M, 1, rng=rng)[0]
    if not args.multi_robot:
        print(f"map {args.map} {M.shape}  start {start}  goal {goal}")

    if args.multi_robot:
        fig = run_multi(args, M, rng)
    elif args.dynamic_obstacles:
        fig = run_dynamic(args, M, start, goal, rng)
    else:
        fig = run_single(args, M, start, goal, rng)

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=120, bbox_inches='tight')
        print(f"figure saved to {args.save}")
    else:
        plt.show()


if __name__ == '__main__':
    main()
