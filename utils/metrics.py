"""Path metrics and multi-trial aggregation."""

import numpy as np


def path_length(path):
    """Total euclidean length of a path given as a list of (x, y) points."""
    if not path or len(path) < 2:
        return 0.0
    pts = np.asarray(path, dtype=float)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


class TrialStats:
    """Accumulates per-trial results for one planner and reports summary stats."""

    def __init__(self, name):
        self.name = name
        self.times = []
        self.lengths = []
        self.iterations = []
        self.failures = 0

    def record(self, elapsed, path, iterations=None):
        self.times.append(elapsed)
        if path:
            self.lengths.append(path_length(path))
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
        def mean_std(xs):
            return (float(np.mean(xs)), float(np.std(xs))) if xs else (float('nan'), float('nan'))

        t_mean, t_std = mean_std(self.times)
        l_mean, l_std = mean_std(self.lengths)
        return {
            'name': self.name,
            'trials': self.trials,
            'successes': self.successes,
            'time_mean': t_mean, 'time_std': t_std,
            'length_mean': l_mean, 'length_std': l_std,
            'iterations_mean': float(np.mean(self.iterations)) if self.iterations else float('nan'),
        }

    def __str__(self):
        s = self.summary()
        return (f"{s['name']:<12} success {s['successes']}/{s['trials']}  "
                f"time {s['time_mean']:.2f}±{s['time_std']:.2f} s  "
                f"length {s['length_mean']:.1f}±{s['length_std']:.1f} px  "
                f"iters {s['iterations_mean']:.0f}")
