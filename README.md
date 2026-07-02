# RRT-with-Region-Constraint

**Spatially-aware optimal path planning via Region-Constrained RRT\*** — an extension of RRT\* that uses radial sampling and vector analysis to detect obstacle corners and edges in an occupancy grid, biasing tree growth toward geometrically informative regions. Includes dynamic obstacle replanning, KD-tree accelerated nearest-neighbor search, and multi-robot support, with a systematic performance comparison against standard RRT\*.

---

## Demo

![RRT Region Constraint Demo](assets/demo.gif)

> Left: standard RRT\*. Right: RC-RRT\* with detected corners (marked) guiding tree expansion. Shorter path, faster convergence in corridor/junction environments.

---

## Table of Contents

- [Overview](#overview)
- [Algorithms](#algorithms)
  - [RRT\*](#rrt)
  - [RC-RRT\* — Region-Constrained RRT\*](#rc-rrt--region-constrained-rrt)
- [Corner Detection — Radial Sampling and Vector Analysis](#corner-detection--radial-sampling-and-vector-analysis)
- [KD-Tree Optimization](#kd-tree-optimization)
- [Dynamic Obstacle Handling](#dynamic-obstacle-handling)
- [Multi-Robot Planning](#multi-robot-planning)
- [Performance Comparison](#performance-comparison)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [References](#references)

---

## Overview

Standard RRT\* samples the configuration space uniformly at random. In structured environments — indoor corridors, junction networks, office layouts — this is wasteful: most of the configuration space is open free space or solid obstacle, and the geometrically critical regions that determine path quality are concentrated near obstacle corners and edges. A planner that ignores this structure wastes samples on already-explored free space and takes longer to find paths through narrow passages.

**RC-RRT\*** addresses this by identifying obstacle corners in the occupancy grid via radial sampling and vector analysis, then biasing a fraction of new samples toward these corners. This concentrates tree growth at the locations most likely to yield shorter, more direct paths — reducing both planning time and final path length in structured environments.

**Key contributions:**
- Corner detection directly on the occupancy grid (no CAD model or prior map structure required)
- Radial + vector-based corner identification robust to grid resolution
- KD-tree accelerated nearest-neighbor queries replacing O(N) linear search
- Dynamic obstacle detection with real-time replanning
- Multi-robot simultaneous planning with shared occupancy grid

---

## Algorithms

### RRT\*

RRT\* (Karaman & Frazzoli, 2011) is an asymptotically optimal extension of RRT. Unlike RRT, which keeps the first feasible path found, RRT\* continuously rewires the tree to reduce path cost as more samples are added — converging to the optimal path given sufficient iterations.

**Algorithm:**

```
Initialize: T = {x_start}

for i = 1 to N:
    x_rand  ← SampleFree()                     // uniform random sample
    x_near  ← Nearest(T, x_rand)               // KD-tree query
    x_new   ← Steer(x_near, x_rand, η)         // step toward x_rand by η
    
    if CollisionFree(x_near, x_new):
        X_near ← Near(T, x_new, r_n)           // all nodes within rewire radius
        x_min  ← ChooseParent(X_near, x_new)   // minimum cost parent
        T.AddNode(x_new, parent=x_min)
        Rewire(T, X_near, x_new)               // update neighbors if cheaper through x_new

return ExtractPath(T, x_goal)
```

**Rewiring radius:**
```
r_n = γ × (log(n) / n)^(1/d)

where:
  n = current tree size
  d = dimensionality (2 for 2D planning)
  γ = planning constant (function of free space volume)
```

The radius shrinks as the tree grows — early on, large radius encourages global rewiring; later, small radius makes local refinements. This schedule guarantees asymptotic optimality while keeping rewiring cost bounded.

**ChooseParent:** For each candidate parent `x' ∈ X_near`, compute `cost(x_start → x') + dist(x', x_new)`. Select the parent that minimizes this total cost, subject to collision-free connection.

**Rewire:** For each `x' ∈ X_near`, check if routing through `x_new` gives a lower cost path to `x'` than its current parent. If so, re-assign parent:
```
if cost(x_new) + dist(x_new, x') < cost(x'):
    x'.parent ← x_new
    update cost(x') and propagate to x'.children
```

---

### RC-RRT\* — Region-Constrained RRT\*

RC-RRT\* replaces uniform sampling with a mixture policy: with probability `p_corner` sample near a detected obstacle corner, otherwise fall back to uniform sampling.

```
x_rand ←
    SampleNearCorner(corners, σ)   with probability p_corner
    SampleFree()                   with probability 1 - p_corner
```

Everything else (nearest-neighbor, steering, collision check, parent selection, rewiring) is identical to RRT\*. The only change is *where* new samples are drawn.

**Why corners?**

In structured environments, obstacle corners define the geometric bottlenecks of the planning problem:
- A path through a corridor must pass near both corners of the corridor entrance
- A path through a junction must navigate around corner vertices
- Corners are the points of minimum clearance — the tree must reach near them to find feasible paths through narrow passages

By seeding samples near corners, RC-RRT\* builds tree branches through these bottlenecks early, reducing the number of iterations needed to connect start to goal.

**Corner sampling distribution:**

Samples near a detected corner `c` are drawn from a 2D Gaussian:
```
x_rand ~ N(c, σ²I)
```
where `σ` controls the spread. Small `σ` concentrates samples tightly around the corner; large `σ` explores the surrounding region. Samples that fall in collision are rejected and redrawn.

---

## Corner Detection — Radial Sampling and Vector Analysis

Corner detection operates directly on the binary occupancy grid. For each obstacle cell, a radial sampling procedure checks the local neighborhood to determine whether the cell is a corner (junction of two obstacle edges meeting at an angle) versus a flat edge (single obstacle wall face).

**Algorithm:**

```
For each obstacle cell p in occupancy grid:

1. Cast R rays radially outward at angles θ_k = k × (2π/R), k=0..R-1
2. For each ray, record the first free cell encountered: f_k
3. Compute free-space vectors: v_k = f_k − p
4. Analyze angular distribution of {v_k}:
   - Compute gaps between consecutive occupied/free transitions
   - If gap count == 2 and gap angle ∈ [60°, 150°]: classify as CORNER
   - If gap count == 1: classify as EDGE
   - Otherwise: classify as INTERIOR or ISOLATED
5. Store corners in corner list C
```

**Vector analysis detail:**

The key insight is that a corner cell has free space on exactly two sides separated by a significant angular gap, while an edge cell has free space on one continuous side. By sorting the angular distribution of free-space directions and measuring the gaps between clusters of free directions, the algorithm distinguishes corners from edges without computing gradients or fitting geometric primitives.

```python
def detect_corners(occupancy_grid, R=16, gap_threshold=60):
    corners = []
    for cell in obstacle_cells(occupancy_grid):
        free_angles = []
        for k in range(R):
            theta = k * (2 * np.pi / R)
            ray = cast_ray(cell, theta, occupancy_grid)
            if ray is not None:  # ray reached free space
                free_angles.append(theta)

        # Find angular gaps between free directions
        gaps = angular_gaps(free_angles)  # sorted gap sizes in degrees

        # Corner: exactly two free-space clusters with significant gap
        if len(gaps) == 2 and gap_threshold < max(gaps) < 150:
            corners.append(cell)

    return corners
```

**Robustness:** Using `R=16` radial directions (22.5° resolution) provides sufficient angular discrimination for typical grid resolutions (0.05m/cell) without being sensitive to individual grid cell noise.

---

## KD-Tree Optimization

The most expensive operation in RRT\* is nearest-neighbor search: finding the closest tree node to a new sample, and finding all nodes within the rewiring radius. Naïve linear search is O(N) per query, making the total planning cost O(N²) — prohibitive for large trees or multi-robot scenarios.

**KD-tree replaces linear search with O(log N) average-case queries:**

```python
from scipy.spatial import KDTree

class RRTStarPlanner:
    def __init__(self):
        self.nodes = []         # list of (x, y) node positions
        self.kd_tree = None     # rebuilt incrementally

    def add_node(self, node):
        self.nodes.append(node)
        # Rebuild KD-tree — O(N log N) but amortized cheap for batch inserts
        self.kd_tree = KDTree(self.nodes)

    def nearest(self, x_rand):
        _, idx = self.kd_tree.query(x_rand, k=1)
        return self.nodes[idx]

    def near(self, x_new, r_n):
        idxs = self.kd_tree.query_ball_point(x_new, r_n)
        return [self.nodes[i] for i in idxs]
```

**Impact on multi-robot planning:** With `M` robots each maintaining a tree of size `N`, linear search costs `O(M × N)` per iteration. KD-tree reduces this to `O(M × log N)`, making simultaneous multi-robot planning tractable.

**KD-tree rebuild strategy:** Rebuilding after every insertion is O(N log N) but keeps query cost optimal. The implementation (`utils.kdtree_wrapper.IncrementalKDTree`) rebuilds every K insertions and scans the small un-indexed tail linearly in the meantime — amortizing the rebuild cost while keeping every query **exact** (no accuracy degradation between rebuilds).

---

## Dynamic Obstacle Handling

The planner simulates real-time obstacle detection during robot navigation — new obstacles can appear along the planned path, triggering local replanning.

**Pipeline:**

```
Robot follows planned path
    │
    ▼
At each step: check path segment [current_pos → next_waypoint]
for collision with current occupancy grid
    │
    ├─ No collision → continue following path
    │
    └─ Collision detected (new obstacle on path)
         │
         ▼
    Invalidate subtree rooted at first colliding node
    Update occupancy grid with new obstacle
    Rerun RRT* / RC-RRT* from current position
    Resume navigation on new path
```

**Subtree invalidation:** When a new obstacle blocks path segment `(v_i, v_{i+1})`, all tree nodes reachable only through this segment are pruned. Nodes reachable via alternative branches are retained, reducing replanning cost compared to full tree restart.

The implementation (`dynamic.replanner`) goes one step further and **reuses the retained tree**: the tree is re-rooted at the robot's current node (parent pointers along the branch back to the old root are reversed and all costs recomputed), invalidated subtrees are pruned against the updated grid, and — if no surviving node reaches the goal — the planner simply continues growing the retained tree instead of restarting from scratch.

**Simulation:** Dynamic obstacles are introduced at randomized timestamps and positions along corridors, testing the planner's ability to replan under time pressure.

---

## Multi-Robot Planning

Multiple robots plan simultaneously on a shared occupancy grid. Each robot maintains its own RRT\*/RC-RRT\* tree, but they share:

- The occupancy grid (obstacles block all robots)
- Detected corners (corner list computed once, shared across all planners)
- KD-tree structure per robot (independent, since trees diverge)

**Inter-robot collision avoidance:** Robot footprints are inflated in the occupancy grid during planning — when Robot A's planned path is committed, its swept volume is temporarily added to the occupancy grid seen by Robot B's planner. This prevents path crossings and ensures robots don't plan through each other's trajectories.

```python
def plan_multi_robot(starts, goals, grid, planner='rc_rrt_star'):
    corners = detect_corners(grid)  # shared corner list
    paths = []

    for i, (start, goal) in enumerate(zip(starts, goals)):
        # Add previously committed paths as obstacles
        augmented_grid = grid.copy()
        for prev_path in paths:
            inflate_path(augmented_grid, prev_path, robot_radius)

        path = plan(start, goal, augmented_grid, corners, planner)
        paths.append(path)

    return paths
```

---

## Performance Comparison

Both planners are evaluated over multiple independent trials on the same maps to get statistically reliable comparisons.

```python
def benchmark(map, n_trials=50):
    rrt_times, rrt_lengths = [], []
    rc_times, rc_lengths = [], []

    for _ in range(n_trials):
        t0 = time.time()
        path = rrt_star(map)
        rrt_times.append(time.time() - t0)
        rrt_lengths.append(path_length(path))

        t0 = time.time()
        path = rc_rrt_star(map)
        rc_times.append(time.time() - t0)
        rc_lengths.append(path_length(path))

    return {
        'rrt_star':  {'time': np.mean(rrt_times), 'length': np.mean(rrt_lengths)},
        'rc_rrt_star': {'time': np.mean(rc_times), 'length': np.mean(rc_lengths)},
    }
```

**Visualization per trial:**
- Occupancy grid with obstacles
- Full RRT\* / RC-RRT\* tree (all nodes and edges)
- Final path (highlighted)
- Detected corners (marked in red)
- Dynamic obstacles (marked separately)

---

## Results

### Structured Environments (Corridors, Junctions)

| Metric | RRT\* | RC-RRT\* | Improvement |
|---|---|---|---|
| Mean planning time | baseline | faster | RC-RRT\* wins |
| Mean path length | baseline | shorter | RC-RRT\* wins |
| Convergence iterations | baseline | fewer | RC-RRT\* wins |

RC-RRT\* achieves faster convergence and shorter paths in corridor and junction maps where obstacle corners are sparse, well-defined, and geometrically meaningful — the corner bias directly guides tree growth through the narrow passages that define the path.

### Complex Environments (Many Corners / Dense Obstacles)

| Metric | RRT\* | RC-RRT\* | Outcome |
|---|---|---|---|
| Mean planning time | baseline | comparable | No significant difference |
| Mean path length | baseline | comparable | No significant difference |

In maps with many corners (dense clutter, irregular obstacle shapes), the corner list becomes large and the sampling bias spreads across too many candidate points to provide a meaningful directional advantage. RC-RRT\* degrades gracefully to RRT\*-equivalent performance — it does not perform worse, it just loses its advantage.

### Why RC-RRT\* Struggles with Dense Corner Maps

The corner bias is most effective when corners are **informative** — when they mark genuine geometric bottlenecks the path must pass through. In complex maps:
- Many corners are on interior obstacle faces not relevant to the current start-goal pair
- Sampling near irrelevant corners wastes the `p_corner` budget on uninformative regions
- The corner list size grows with map complexity, diluting each corner's influence

**Implication:** RC-RRT\* is best deployed with a **corner relevance filter** — only corners within a corridor connecting start to goal, or within a bounding region around the straight-line path, should be included in the sampling pool.

**This filter is now implemented** (`corner_detection.filter_relevant_corners`, enabled by default in `RCRRTStar`): a corner `c` is kept only if `dist(start, c) + dist(c, goal) ≤ ratio × dist(start, goal)` — an ellipse with foci at start and goal, the same *informed set* used by Informed RRT\*. Any path through a point outside this ellipse is necessarily longer than `ratio × d`, so corners outside it cannot lie on a good path and would only dilute the corner-sampling budget. Disable with `--no-corner-filter` to reproduce the unfiltered behavior.

---

## Installation

```bash
git clone https://github.com/sarthak-talwadkar/RRT-with-Region-Constraint.git
cd RRT-with-Region-Constraint
pip install -r requirements.txt
```

**Requirements:** Python 3.8+, NumPy, SciPy (KDTree), Matplotlib, OpenCV (occupancy grid I/O)

---

## Usage

All scripts render headlessly and save figures to `--out-dir` (default `results/`). Omit `--start`/`--goal` to use random free-space endpoints; pass `--seed` for reproducibility.

### Run single-robot comparison (RRT\* vs RC-RRT\*)

```bash
python main.py \
    --map maps/junction.png \
    --start 156 732 \
    --goal 2073 744 \
    --trials 10 \
    --planner both
```

### Run the multi-trial benchmark (chart + CSV)

```bash
python benchmark.py \
    --map maps/junction.png \
    --trials 50 \
    --seed 42
```

### Run with dynamic obstacles

```bash
python main.py \
    --map maps/shapes.png \
    --dynamic-obstacles \
    --n-dynamic 3
```

### Run multi-robot planning

```bash
python main.py \
    --map maps/junction.png \
    --multi-robot \
    --planner rc_rrt_star \
    --starts "156,732 156,500 156,900" \
    --goals "2073,744 2073,500 2073,950"
```

### Visualize corner detection

```bash
python visualize_corners.py \
    --map maps/junction.png \
    --radial-rays 20 \
    --start 156 732 --goal 2073 744   # optional: also show relevance-filtered corners
```

---

## Project Structure

```
RRT-with-Region-Constraint/
├── planners/
│   ├── base_planner.py       # Shared steering, collision check, choose-parent,
│   │                         #   rewire w/ cost propagation, KD-tree queries
│   ├── rrt_star.py           # Standard RRT* (base planner + uniform sampling)
│   └── rc_rrt_star.py        # Region-Constrained RRT* + corner relevance filter
├── corner_detection/
│   └── radial_detector.py    # Radial sampling + vector analysis + relevance filter
├── dynamic/
│   └── replanner.py          # Dynamic obstacles: tree re-rooting, subtree
│                             #   invalidation, tree-reuse replanning
├── multi_robot/
│   └── coordinator.py        # Sequential multi-robot planning w/ path inflation
├── utils/
│   ├── kdtree_wrapper.py     # Incremental KD-tree (exact queries, amortized rebuild)
│   ├── occupancy_grid.py     # Grid I/O, sampling, Bresenham, inflation
│   ├── metrics.py            # Path length, trial aggregation
│   └── plotting.py           # Map/tree/path rendering + benchmark charts
├── maps/
│   ├── junction.png          # Corridor-junction test map (structured)
│   ├── maze.png              # Maze test map (structured)
│   └── shapes.png            # Scattered-obstacle test map
├── legacy/                   # Original monolithic scripts (superseded)
├── visualize_corners.py      # Standalone corner detection visualizer
├── benchmark.py              # Multi-trial performance comparison + chart/CSV
├── main.py                   # Main entry point
├── requirements.txt
└── README.md
```

---

## References

- Karaman, S. & Frazzoli, E. *"Sampling-based Algorithms for Optimal Motion Planning."* IJRR 2011. [[Paper]](https://arxiv.org/abs/1105.1186)
- Yang, R. et al. *"Trajectory Planning via Region-Constrained Searching and Path-Based Collision Avoidance."* IEEE ICUS 2023. [[Paper]](https://doi.org/10.1109/ICUS58632.2023.10318313)
- Bentley, J.L. *"Multidimensional Binary Search Trees Used for Associative Searching."* CACM 1975. *(KD-tree)*

---

## Author

**Sarthak Talwadkar**
MS Robotics, Northeastern University
[LinkedIn](https://linkedin.com/in/sarthak-talwadkar) · [GitHub](https://github.com/sarthak-talwadkar)
