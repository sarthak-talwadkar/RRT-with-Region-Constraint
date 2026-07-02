"""Shared matplotlib rendering for maps, trees, paths and benchmark charts.

Colors come from a CVD-validated categorical palette; planner identity is
fixed (RRT* is always blue, RC-RRT* always orange) so figures stay
comparable across scripts.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    'rrt_star': '#2a78d6',    # blue  — categorical slot 1
    'rc_rrt_star': '#eb6834', # orange — categorical slot 8
    'corner': '#e34948',      # red
    'corner_filtered': '#e87ba4',
    'start': '#008300',       # green
    'goal': '#4a3aa7',        # violet
    'tree': '#9a9891',        # recessive gray for tree edges
    'obstacle': '#e34948',
    'text': '#0b0b0b',
}

PLANNER_LABELS = {'rrt_star': 'RRT*', 'rc_rrt_star': 'RC-RRT*'}


def plot_map(ax, M):
    ax.imshow(np.asarray(M), cmap='gray', origin='upper', vmin=0, vmax=1)
    ax.axis('off')


def plot_tree(ax, nodes, color=COLORS['tree']):
    for node in nodes:
        if node.parent is not None:
            ax.plot([node.x, node.parent.x], [node.y, node.parent.y],
                    color=color, linewidth=0.5, alpha=0.5, zorder=1)


def plot_path(ax, path, color, label=None, linewidth=2.0, alpha=1.0, linestyle='-'):
    if not path:
        return
    xs, ys = zip(*path)
    ax.plot(xs, ys, color=color, linewidth=linewidth, alpha=alpha,
            linestyle=linestyle, label=label, zorder=3,
            solid_capstyle='round')


def plot_points(ax, points, color, size=12, label=None, marker='o', zorder=4):
    if not points:
        return
    xs, ys = zip(*points)
    ax.scatter(xs, ys, s=size, color=color, label=label, marker=marker,
               zorder=zorder, edgecolors='white', linewidths=0.3)


def plot_start_goal(ax, start, goal):
    plot_points(ax, [start], COLORS['start'], size=80, label='start', marker='o', zorder=5)
    plot_points(ax, [goal], COLORS['goal'], size=100, label='goal', marker='*', zorder=5)


def plot_planner_result(ax, planner, kind, corners=None, title=None):
    """Render one planner's map, tree, corners (if any) and final path."""
    plot_map(ax, planner.map)
    plot_tree(ax, planner.node_list)
    if corners:
        plot_points(ax, corners, COLORS['corner'], size=6, label='corners')
    plot_path(ax, planner.path, COLORS[kind], label=PLANNER_LABELS[kind])
    plot_start_goal(ax, planner.start.position(), planner.goal.position())
    if title:
        ax.set_title(title, fontsize=10, color=COLORS['text'])
    ax.legend(loc='upper right', fontsize=7, framealpha=0.9)


def benchmark_chart(summaries, out_path):
    """Grouped comparison of planner summaries (one small chart per metric,
    each with its own axis — never a dual-axis chart)."""
    metrics = [
        ('mean_time', 'std_time', 'Planning time (s)'),
        ('mean_length', 'std_length', 'Path length (px)'),
        ('mean_iterations', None, 'Iterations to goal'),
        ('success_rate', None, 'Success rate'),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.4))
    fig.patch.set_facecolor('#fcfcfb')

    keys = [s['name'] for s in summaries]
    colors = [COLORS.get(k, COLORS['tree']) for k in keys]
    labels = [PLANNER_LABELS.get(k, k) for k in keys]

    for ax, (mkey, skey, mlabel) in zip(axes, metrics):
        values = [s[mkey] for s in summaries]
        errs = [s[skey] for s in summaries] if skey else None
        x = np.arange(len(values))
        bars = ax.bar(x, values, width=0.55, color=colors,
                      yerr=errs, ecolor='#52514e', capsize=3)
        for bar, v in zip(bars, values):
            if np.isfinite(v):
                txt = f'{v:.2f}' if v < 10 else f'{v:.0f}'
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        txt, ha='center', va='bottom', fontsize=8, color='#0b0b0b')
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(mlabel, fontsize=10, color='#0b0b0b')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#c3c2b7')
        ax.tick_params(colors='#52514e', labelsize=8)
        ax.grid(axis='y', color='#e8e7e2', linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        if mkey == 'success_rate':
            ax.set_ylim(0, 1.05)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return out_path


def save_figure(fig, out_path, show=False):
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    if show:  # only works with an interactive backend
        plt.show()
    plt.close(fig)
    return out_path
