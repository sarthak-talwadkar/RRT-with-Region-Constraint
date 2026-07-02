"""Standard RRT* (Karaman & Frazzoli 2011) with KD-tree acceleration.

All the machinery lives in BaseRRT; this class only fixes the sampling
policy to goal-biased uniform sampling.
"""

from .base_planner import BaseRRT


class RRTStar(BaseRRT):
    pass
