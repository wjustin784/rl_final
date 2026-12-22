"""Small statistics helpers for S3 (S3_METRICS.md appendix B, points 8 and 10)."""
import numpy as np


def icc1(values, groups):
    """One-way random-effects ICC(1) with the k0 correction for unequal group sizes."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    _, g = np.unique(groups, return_inverse=True)
    n = np.bincount(g).astype(float)
    k, N = len(n), n.sum()
    if k < 2 or N <= k:
        return np.nan
    mean = np.bincount(g, values) / n
    msb = (n * (mean - values.mean()) ** 2).sum() / (k - 1)
    msw = ((values - mean[g]) ** 2).sum() / (N - k)
    k0 = (N - (n ** 2).sum() / N) / (k - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw)


def ci(x, level=95):
    x = np.asarray(x, float)
    a = (100 - level) / 2
    return tuple(np.percentile(x, [a, 100 - a]))
