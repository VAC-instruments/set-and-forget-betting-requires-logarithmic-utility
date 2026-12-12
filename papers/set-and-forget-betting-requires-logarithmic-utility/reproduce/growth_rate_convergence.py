"""The growth rate of the plug-in Kelly e-process against the relative entropy.

Writes ``growth_rate_convergence.json``, the stored result of the same name in ``results/``.

The finite-T gap, the mean over trajectories of each trajectory's gap,

    g(T) := E|T^{-1} log E_T^* - D_KL(p || p_0)|

should converge as O(T^{-1/2}) (Monte-Carlo regime, B fixed, T growing). Each trajectory draws
its Bernoulli rate p from a Beta(alpha, beta) family and holds it fixed; the Kelly e-process bets
the running MLE plug-in against the simple null p_0 = 1/2. The script reports

    T^{-1} E[log E_T^*]   against   D_KL(Ber(p) || Ber(1/2))

for T in {20, 50, 100, 200, 500, 1000, 2000, 5000, 10000}, with B = 500 trajectories per
(family, T) cell and the Beta families {(1,1), (2,1), (1,2), (5,5), (0.5,0.5)}, with BCa
intervals and the fitted log-log slope of g(T) on log T, near -1/2 in the Monte-Carlo regime. The
U-shaped family (0.5, 0.5) has heavier-tailed log-likelihood ratios (Var_p[log(p/p_0)] is larger
there) and so a larger asymptotic constant.

Run from this folder's parent: ``python reproduce/growth_rate_convergence.py --out-dir <dir>``. It
needs numpy.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

NAME = "growth_rate_convergence"

SEED = 20260514
P0 = 0.5  # simple null rate

T_GRID = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
B_TRAJ = 500  # trajectories per cell
BETA_FAMILIES = [
    ("Beta(1,1)", 1.0, 1.0),
    ("Beta(2,1)", 2.0, 1.0),
    ("Beta(1,2)", 1.0, 2.0),
    ("Beta(5,5)", 5.0, 5.0),
    ("Beta(0.5,0.5)", 0.5, 0.5),
]


def bernoulli_kl(p: float, q: float) -> float:
    """KL(Ber(p) || Ber(q)) in nats."""
    eps = 1e-12
    p = float(np.clip(p, eps, 1.0 - eps))
    q = float(np.clip(q, eps, 1.0 - eps))
    return p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))


def asymptotic_var_loglr(p: float, p0: float = P0) -> float:
    """Var_p[log(p(X)/p0(X))] for Ber(p) vs Ber(p0), X ~ Ber(p).

    The log-likelihood-ratio under X=1 is log(p/p0); under X=0 is
    log((1-p)/(1-p0)); expectation is D_KL(p||p0); variance is
    p(1-p)*(log(p(1-p0)/((1-p)p0)))^2.
    """
    eps = 1e-12
    p = float(np.clip(p, eps, 1.0 - eps))
    p0 = float(np.clip(p0, eps, 1.0 - eps))
    delta = np.log(p / p0) - np.log((1.0 - p) / (1.0 - p0))
    return p * (1.0 - p) * delta * delta


def kelly_loglr_mle_plugin(rng: np.random.Generator, p_true: float, T: int) -> float:
    """Compute log E_T^* under the Kelly e-process with running-MLE plug-in.

    The Kelly e-process at step t uses an estimate p_hat_t from data
    1..t-1 (predictive: the bet at step t is independent of X_t):
        log E_T^* = sum_{t=1}^T  X_t * log(p_hat_t / p0) + (1-X_t) * log((1-p_hat_t)/(1-p0))
    with p_hat_t computed from prior history using Laplace smoothing
    (Bayesian-MLE), p_hat_t = (S_{t-1} + 1) / (t - 1 + 2), so that the
    estimate is well-defined for t=1 (returns 1/2 = p0, contributing
    zero) — this is the standard plug-in for the GRO-Bernoulli
    construction.
    """
    X = rng.binomial(1, p_true, size=T)
    cum_S = np.cumsum(X)  # cum_S[t] = X_1 + ... + X_{t+1}
    # p_hat_t (for t = 1..T) uses S_{t-1} = cum_S[t-2] when t >= 2, else 0
    S_prev = np.concatenate(([0], cum_S[:-1]))  # length T, S_prev[i] = sum of X_1..X_i (1-indexed shift)
    ts = np.arange(T)  # i = 0..T-1 corresponds to t = i+1
    p_hat = (S_prev + 1.0) / (ts + 2.0)
    # log-likelihood-ratio contribution
    eps = 1e-12
    p_hat = np.clip(p_hat, eps, 1.0 - eps)
    log_ratio = X * np.log(p_hat / P0) + (1 - X) * np.log((1.0 - p_hat) / (1.0 - P0))
    return float(log_ratio.sum())


def bca_ci(samples: np.ndarray, alpha: float = 0.05, n_boot: int = 2000, rng: np.random.Generator | None = None) -> tuple[float, float]:
    """BCa bootstrap CI for the mean."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    samples = np.asarray(samples, dtype=float)
    n = len(samples)
    if n == 0:
        return float("nan"), float("nan")
    theta_hat = samples.mean()
    # Bootstrap replicates
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = samples[idx].mean(axis=1)
    # Bias-correction z0
    from scipy.stats import norm

    prop = float(np.mean(boot < theta_hat))
    prop = float(np.clip(prop, 1e-9, 1.0 - 1e-9))
    z0 = norm.ppf(prop)
    # Acceleration via jackknife
    jk = np.empty(n)
    s_sum = samples.sum()
    for i in range(n):
        jk[i] = (s_sum - samples[i]) / (n - 1)
    jk_mean = jk.mean()
    num = ((jk_mean - jk) ** 3).sum()
    denom = 6.0 * (((jk_mean - jk) ** 2).sum() ** 1.5 + 1e-300)
    a = num / denom
    # Adjusted percentiles
    z_lo = norm.ppf(alpha / 2.0)
    z_hi = norm.ppf(1.0 - alpha / 2.0)
    a_lo = norm.cdf(z0 + (z0 + z_lo) / (1.0 - a * (z0 + z_lo)))
    a_hi = norm.cdf(z0 + (z0 + z_hi) / (1.0 - a * (z0 + z_hi)))
    lo = float(np.quantile(boot, a_lo))
    hi = float(np.quantile(boot, a_hi))
    return lo, hi


def fit_loglog_slope(T_arr: np.ndarray, g_arr: np.ndarray) -> tuple[float, float, float]:
    """OLS log-log fit; returns (slope, intercept, R^2). Skips g<=0."""
    mask = (g_arr > 0) & np.isfinite(g_arr)
    if mask.sum() < 3:
        return float("nan"), float("nan"), float("nan")
    x = np.log(T_arr[mask])
    y = np.log(g_arr[mask])
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    slope, intercept = float(sol[0]), float(sol[1])
    yhat = slope * x + intercept
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum() + 1e-300)
    r2 = 1.0 - ss_res / ss_tot
    return slope, intercept, r2


def fit_slope_with_bootstrap(T_arr: np.ndarray, gaps_per_traj: list[np.ndarray], rng: np.random.Generator, n_boot: int = 500) -> tuple[float, float, float]:
    """Bootstrap the slope by re-drawing per-T trajectory gaps."""
    slopes = []
    for _ in range(n_boot):
        g_boot = np.empty(len(T_arr))
        for i, gs in enumerate(gaps_per_traj):
            idx = rng.integers(0, len(gs), size=len(gs))
            g_boot[i] = float(np.mean(gs[idx]))
        s, _, _ = fit_loglog_slope(T_arr, g_boot)
        if np.isfinite(s):
            slopes.append(s)
    if not slopes:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(slopes)
    return float(np.quantile(arr, 0.025)), float(np.median(arr)), float(np.quantile(arr, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the result is written; never results/")
    args = ap.parse_args()
    t0 = time.time()
    master_rng = np.random.default_rng(SEED)
    results = {"seed": SEED, "T_grid": list(T_GRID), "B_traj": B_TRAJ, "p0": P0, "families": []}
    # We need to retain per-trajectory gap arrays for bootstrap slope fit
    per_family_gap_arrays: dict[str, list[np.ndarray]] = {}
    for name, alpha, beta in BETA_FAMILIES:
        rng_fam = np.random.default_rng(master_rng.integers(0, 2**63 - 1))
        gap_per_T: list[np.ndarray] = []
        rows = []
        for T in T_GRID:
            loglr = np.empty(B_TRAJ)
            kl_vals = np.empty(B_TRAJ)
            var_vals = np.empty(B_TRAJ)
            for b in range(B_TRAJ):
                p_true = float(rng_fam.beta(alpha, beta))
                p_true = float(np.clip(p_true, 1e-6, 1.0 - 1e-6))
                loglr[b] = kelly_loglr_mle_plugin(rng_fam, p_true, T) / float(T)
                kl_vals[b] = bernoulli_kl(p_true, P0)
                var_vals[b] = asymptotic_var_loglr(p_true)
            per_traj_gap = np.abs(loglr - kl_vals)
            gap_per_T.append(per_traj_gap)
            ci_lo, ci_hi = bca_ci(per_traj_gap, rng=rng_fam)
            rows.append({
                "T": T,
                "mean_growth_rate": float(loglr.mean()),
                "mean_kl": float(kl_vals.mean()),
                "mean_gap_abs_means": float(abs(loglr.mean() - kl_vals.mean())),
                "gap_per_trajectory_mean": float(per_traj_gap.mean()),
                "gap_per_trajectory_ci_lo": ci_lo,
                "gap_per_trajectory_ci_hi": ci_hi,
                "asymptotic_sigma2_mean": float(var_vals.mean()),
            })
        # Fit slope
        T_arr = np.array(T_GRID, dtype=float)
        gs_arr = np.array([r["gap_per_trajectory_mean"] for r in rows])
        slope_pt, intercept_pt, r2 = fit_loglog_slope(T_arr, gs_arr)
        slope_lo, slope_med, slope_hi = fit_slope_with_bootstrap(T_arr, gap_per_T, rng_fam)
        # T=1000 row check
        idx_1000 = T_GRID.index(1000)
        gap_1000 = rows[idx_1000]["gap_per_trajectory_mean"]
        kl_1000 = rows[idx_1000]["mean_kl"]
        rel_1000 = float(gap_1000 / max(kl_1000, 1e-12))
        per_family_gap_arrays[name] = gap_per_T
        results["families"].append({
            "name": name,
            "alpha": alpha,
            "beta": beta,
            "rows": rows,
            "slope_point": slope_pt,
            "slope_intercept": intercept_pt,
            "slope_r2": r2,
            "slope_ci_lo": slope_lo,
            "slope_median": slope_med,
            "slope_ci_hi": slope_hi,
            "T1000_relative_gap": rel_1000,
            "T1000_meets_005_bound": bool(rel_1000 <= 0.05),
        })
    # Stratification headline: heavy-tail vs bell-shape constant
    sig_us = next((f["rows"][-1]["asymptotic_sigma2_mean"] for f in results["families"] if f["name"] == "Beta(0.5,0.5)"), float("nan"))
    sig_bell = next((f["rows"][-1]["asymptotic_sigma2_mean"] for f in results["families"] if f["name"] == "Beta(5,5)"), float("nan"))
    results["sigma2_ushape_vs_bell"] = {"ushape_05_05": sig_us, "bell_5_5": sig_bell,
                                        "ushape_dominates": bool(sig_us > sig_bell)}
    # The criteria fixed before the run: slope within 0.35 of -1/2, and a relative gap
    # at most 0.05 at T = 1000
    results["pre_reg"] = {
        "slope_minus_half_band_low": -0.85,
        "slope_minus_half_band_high": -0.15,
        "n_families": len(BETA_FAMILIES),
        "n_families_slope_in_pm_035_of_minus_half": int(sum(1 for f in results["families"]
                                                           if -0.85 <= f["slope_median"] <= -0.15)),
        "n_families_T1000_rel_le_005": int(sum(1 for f in results["families"]
                                              if f["T1000_meets_005_bound"])),
    }
    results["wall_time_sec"] = time.time() - t0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{NAME}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"done in {results['wall_time_sec']:.1f}s")
    for fam in results["families"]:
        print(f"  {fam['name']:20s}  slope={fam['slope_median']:+.3f} "
              f"[{fam['slope_ci_lo']:+.3f}, {fam['slope_ci_hi']:+.3f}]  "
              f"R^2={fam['slope_r2']:.3f}  "
              f"T=1000 rel_gap={fam['T1000_relative_gap']:.4f}")
    print(f"Slope-band hits (-1/2 ± 0.35): "
          f"{results['pre_reg']['n_families_slope_in_pm_035_of_minus_half']}/{len(BETA_FAMILIES)}")
    print(f"T=1000 rel-gap ≤ 0.05 hits: "
          f"{results['pre_reg']['n_families_T1000_rel_le_005']}/{len(BETA_FAMILIES)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
