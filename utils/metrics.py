"""Path metrics and multi-trial aggregation."""

import numpy as np


def calculate_path_length(path):
    """Total Euclidean length of a path given as a list of (x, y) points."""
    if not path or len(path) < 2:
        return 0.0
    pts = np.asarray(path, dtype=float)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


class TrialAggregator:
    """Collects per-trial planning results and reports summary statistics."""

    def __init__(self, name):
        self.name = name
        self.times = []
        self.lengths = []      # successful trials only
        self.iterations = []   # successful trials only
        self.failures = 0

    def record(self, elapsed, path, iterations=None):
        self.times.append(elapsed)
        if path:
            self.lengths.append(calculate_path_length(path))
            if iterations is not None:
                self.iterations.append(iterations)
        else:
            self.failures += 1

    @property
    def trials(self):
        return len(self.times)

    @property
    def successes(self):
        return self.trials - self.failures

    def summary(self):
        return {
            'name': self.name,
            'trials': self.trials,
            'successes': self.successes,
            'success_rate': self.successes / self.trials if self.trials else float('nan'),
            'mean_time': float(np.mean(self.times)) if self.times else float('nan'),
            'std_time': float(np.std(self.times)) if self.times else float('nan'),
            'mean_length': float(np.mean(self.lengths)) if self.lengths else float('nan'),
            'std_length': float(np.std(self.lengths)) if self.lengths else float('nan'),
            'mean_iterations': float(np.mean(self.iterations)) if self.iterations else float('nan'),
        }

    def __str__(self):
        s = self.summary()
        return (f"{s['name']}: {s['successes']}/{s['trials']} succeeded | "
                f"time {s['mean_time']:.2f}±{s['std_time']:.2f} s | "
                f"length {s['mean_length']:.1f}±{s['std_length']:.1f} px | "
                f"iterations {s['mean_iterations']:.0f}")
