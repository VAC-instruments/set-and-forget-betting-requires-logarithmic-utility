"""Shared helpers of the real-data studies in ``reproduce/``.

The studies build cumulative log-domain e-processes and online-learning value traces on real
sequential streams, and read role gaps, regret or anytime power off them. This module holds what
they share: the normal CDF and its inverse, the BCa and moving-block bootstrap intervals on a
mean, the first Ville crossing of a log e-process, a logarithmic grid of horizons, the
conversion of results to JSON-ready types, and the writer of per-cell rows. It needs only numpy.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Normal CDF and inverse CDF, with no scipy dependency.                       #
# --------------------------------------------------------------------------- #


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    p = max(min(p, 1.0 - 1e-12), 1e-12)
    a = [
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
        3.754408661907416e00,
    ]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


# --------------------------------------------------------------------------- #
# BCa bootstrap on the sample mean.                                           #
# --------------------------------------------------------------------------- #


def bca_bootstrap_mean(
    samples: np.ndarray,
    *,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """BCa (1-alpha) CI on the sample mean; (point, lo, hi).

    Degenerate (all-equal) samples short-circuit to a point interval so the
    identically-zero log role-gap does not divide by zero in the
    acceleration term.
    """
    samples = np.asarray(samples, dtype=np.float64)
    point = float(np.mean(samples))
    n = samples.size
    if n < 5:
        return point, float("nan"), float("nan")
    if float(np.ptp(samples)) == 0.0:
        return point, point, point
    rng = np.random.default_rng(seed)
    boots = np.array([np.mean(samples[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    z0 = _norm_ppf((boots < point).mean() + 0.5 * (boots == point).mean())
    jk = np.array([np.mean(np.delete(samples, i)) for i in range(n)])
    jk_mean = jk.mean()
    num = ((jk_mean - jk) ** 3).sum()
    den = 6.0 * (((jk_mean - jk) ** 2).sum() ** 1.5 + 1e-300)
    a_hat = num / den
    z_lo = _norm_ppf(alpha / 2)
    z_hi = _norm_ppf(1.0 - alpha / 2)
    p_lo = _norm_cdf(z0 + (z0 + z_lo) / (1.0 - a_hat * (z0 + z_lo)))
    p_hi = _norm_cdf(z0 + (z0 + z_hi) / (1.0 - a_hat * (z0 + z_hi)))
    sb = np.sort(boots)
    return point, float(sb[int(p_lo * (n_boot - 1))]), float(sb[int(p_hi * (n_boot - 1))])


def block_bootstrap_mean(
    samples: np.ndarray,
    *,
    block: int = 50,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Moving-block bootstrap percentile CI on the mean of a temporally
    dependent sequence (block preserves short-range structure)."""
    samples = np.asarray(samples, dtype=np.float64)
    n = samples.size
    point = float(np.mean(samples))
    if n < max(5, block):
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts_max = n - block
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        means[b] = samples[idx].mean()
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1.0 - alpha / 2))
    return point, lo, hi


# --------------------------------------------------------------------------- #
# Ville crossing helper.                                                      #
# --------------------------------------------------------------------------- #


def ville_first_crossing(log_e_path: np.ndarray, alpha: float = 0.05) -> int:
    """First step at which the running-max log e-process crosses
    log(1/alpha); returns len+1 (= no crossing) if it never does."""
    thresh = -math.log(alpha)
    run = np.maximum.accumulate(log_e_path)
    crossed = run >= thresh
    if not crossed.any():
        return int(log_e_path.size) + 1
    return int(np.argmax(crossed)) + 1


def log_steps(T: int, n: int = 24) -> list[int]:
    """A logarithmic grid of horizons / truncations in [1, T] (unique, sorted,
    endpoint included)."""
    if T <= 1:
        return [max(1, T)]
    pts = np.unique(np.round(np.logspace(0, math.log10(T), num=n)).astype(int))
    pts = pts[(pts >= 1) & (pts <= T)]
    out = sorted(set(pts.tolist()) | {T})
    return out


def jsonable(x):  # noqa: ANN001, ANN201
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(e) for e in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, (bool, str, int, float, type(None))):
        return x
    return str(x)


def write_cells(path: Path, cells: list[dict], *, smoke: bool = False) -> int:
    """Write one JSON line per cell, sorted by ``cell_id`` and with sorted keys; return the count.

    Each row carries ``schema_version`` 1 and ``run_mode`` (``production``, or ``smoke`` for a
    reduced run), as the stored rows do.
    """
    rows = sorted((jsonable(c) for c in cells), key=lambda c: c["cell_id"])
    with Path(path).open("w") as fh:
        for row in rows:
            row = {**row, "schema_version": 1, "run_mode": "smoke" if smoke else "production"}
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return len(rows)
