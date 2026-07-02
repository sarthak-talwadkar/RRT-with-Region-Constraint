"""Standard RRT* (Karaman & Frazzoli, 2011) with KD-tree neighbor queries.

All machinery lives in BaseRRTPlanner; standard RRT* is exactly the base
planner with uniform goal-biased sampling.
"""

from .base_planner import BaseRRTPlanner


class RRTStar(BaseRRTPlanner):
    pass
