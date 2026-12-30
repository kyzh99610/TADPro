"""Group statistics the way the lab reports them.

Descriptive: mean ± SEM ("All descriptive statistics are reported as mean ± standard error of the
mean", Hunt et al. 2020; error bars = SEM, Bruno et al. 2022).

The same animals before and after (Barrus et al. 2026): Shapiro-Wilk on each day's values; if both
are normal (p > 0.05), a two-tailed paired t-test, otherwise the Wilcoxon matched-pairs signed-rank
test.

Independent groups (Hunt et al. 2020, Bruno et al. 2022): Mann-Whitney U; three or more groups:
Kruskal-Wallis, then pairwise Mann-Whitney. Against chance: one-sample Wilcoxon signed-rank
(Hunt et al. 2020). These are in compare_groups.py.
"""

from __future__ import annotations

import numpy as np

NORMAL_ALPHA = 0.05


def _finite(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v[np.isfinite(v)]


def mean_sem(v) -> tuple[float, float, int]:
    """(mean, standard error of the mean, n) of the finite values. SEM is NaN for n < 2."""
    v = _finite(v)
    n = len(v)
    if not n:
        return np.nan, np.nan, 0
    return float(v.mean()), (float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan), n


def fmt_mean_sem(v, scale: float = 1.0, nd: int = 2, unit: str = "") -> str:
    """'1.23 ± 0.08' (unit after both numbers); '–' when there is nothing to average."""
    m, s, n = mean_sem(v)
    if not n:
        return "–"
    if not np.isfinite(s):
        return f"{m * scale:.{nd}f}{unit}"
    return f"{m * scale:.{nd}f} ± {s * scale:.{nd}f}{unit}"


def shapiro_p(v) -> float:
    """Shapiro-Wilk p-value (NaN below 3 values; 0 when all values are equal: not normal)."""
    from scipy import stats

    v = _finite(v)
    if len(v) < 3:
        return np.nan
    if np.ptp(v) == 0:
        return 0.0
    return float(stats.shapiro(v).pvalue)


def paired_test(before, after) -> dict:
    """Two-tailed paired test of the same animals, chosen as in Barrus et al. 2026.

    Returns n (pairs), test, p, the Shapiro-Wilk p of each day, mean change ± SEM, and how many
    animals went up / down."""
    from scipy import stats

    b, a = np.asarray(before, float), np.asarray(after, float)
    ok = np.isfinite(b) & np.isfinite(a)
    b, a = b[ok], a[ok]
    d = a - b
    mc, sc, n = mean_sem(d)
    out = {"n": n, "test": "", "p": np.nan, "shapiro_p_before": shapiro_p(b), "shapiro_p_after": shapiro_p(a),
           "mean_change": mc, "sem_change": sc, "up": int((d > 0).sum()), "down": int((d < 0).sum())}
    if n < 3:
        return out
    if not np.any(d != 0):
        out.update(test="no change", p=1.0)
        return out
    normal = out["shapiro_p_before"] > NORMAL_ALPHA and out["shapiro_p_after"] > NORMAL_ALPHA
    if normal:
        out.update(test="paired t-test", p=float(stats.ttest_rel(a, b).pvalue))
    else:
        out.update(test="Wilcoxon signed-rank", p=float(stats.wilcoxon(a, b).pvalue))
    return out
