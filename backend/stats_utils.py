"""stats_utils.py -- small statistics helpers shared by the study scripts."""
import numpy as np
import pandas as pd


def row_logloss(y, p, eps=1e-15):
    """Log loss of each row (lower is better)."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_bootstrap(loss_a, loss_b, groups, n_boot=500, seed=0):
    """Mean of (loss_a - loss_b) with a 95% interval, resampling whole games (pitches within a game are not
    independent). Negative = a is better than b. An interval that excludes 0 is a real difference."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    codes, _ = pd.factorize(pd.Series(np.asarray(groups)))
    sums = np.bincount(codes, weights=d)
    counts = np.bincount(codes).astype(float)
    g = len(sums)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, g, size=(n_boot, g))
    boots = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}
