"""Finite-sample regret of the plug-in Kelly e-process and Cover's universal portfolio.

Writes ``universal_portfolio_regret.json``, the stored result of the same name in ``results/``.

Cover's universal portfolio is asymptotically O(log T / T) from the best constant-rebalanced
portfolio (CRP) in hindsight. This script measures the finite-sample gap on real binary streams.

Streams:
  - UCI Wine (n=178, 3 classes; 3 binary streams, class against the rest)
  - UCI Iris (n=150, 3 classes; 3 binary streams)
  - OpenML Balance Scale (n=625, 3 classes; 'L' against 'R', dropping 'B', 576 samples)
  - OpenML Pima Indians Diabetes (n=768, 2 classes)
  - simulated Bernoulli streams (p in {0.4, 0.5, 0.6}, n=1000)

Sequential predictors:
  (a) Kelly e-process with the running Laplace (add-one) plug-in.
  (b) Cover's universal portfolio over the grid {p_k = k/100, k=1..99}: each expert is a CRP on
      Ber(p_k), pooled with a uniform prior and updated by Bayes' rule.
  (c) Bayesian e-process with a uniform prior on Ber(p), p in [0, 1]. This is the Beta(1,1)
      mixture, whose sequential form is the add-one plug-in (a), so paths (a) and (c) coincide to
      float64 round-off.
  (d) Hedge at eta in {0.5, 0.75, 1.0, 1.25, 1.5} over the same grid.

Regret R_T = log W_T^{CRP-best} - log W_T^{predictor}, against the best CRP in hindsight. Each
stream reports the regret-against-T curve of each predictor and the log-log slope of Cover's
regret on log T, with BCa intervals over 200 random re-orderings of the stream.

The Wine and Iris data ship with scikit-learn. The two OpenML datasets are fetched by
scikit-learn on the first run and cached under ``--data-dir`` (``data/fetch_data.py openml``
fetches them ahead of time). A dataset that cannot be fetched is skipped with a warning.

Run from this folder's parent: ``python reproduce/universal_portfolio_regret.py --out-dir <dir>``.
It needs numpy, scipy and scikit-learn.
"""

from __future__ import annotations

import argparse
import json
import signal
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

FOLDER = Path(__file__).resolve().parents[1]
NAME = "universal_portfolio_regret"
OPENML_HOME: Path | None = None  # set by main(): scikit-learn's cache for the OpenML datasets

SEED = 20260514
N_RESHUFFLES = 200  # number of paired-bootstrap re-orderings
P0_NULL = 0.5  # null reference for the e-process construction
HEDGE_ETAS = [0.5, 0.75, 1.0, 1.25, 1.5]
COVER_GRID = np.arange(1, 100) / 100.0  # {0.01, 0.02, ..., 0.99}


# ----------- dataset loaders -------------------------------------------

def _alarm_fetch_openml(name: str, version: int = 1, timeout: int = 60):
    """Fetch an OpenML dataset, with a hard SIGALRM timeout where the platform has one."""
    from sklearn.datasets import fetch_openml

    def handler(*a):
        raise TimeoutError(f"OpenML fetch '{name}' timed out at {timeout}s")
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, handler)
        signal.alarm(timeout)
    try:
        return fetch_openml(name=name, version=version, as_frame=False, parser="liac-arff",
                            data_home=None if OPENML_HOME is None else str(OPENML_HOME))
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)


def load_datasets() -> list[dict]:
    """Return the list of {name, stream: np.ndarray of 0/1} streams."""
    out = []
    # UCI Wine: 3 classes -> 3 binary streams (one-vs-rest)
    from sklearn.datasets import load_wine, load_iris

    wine = load_wine()
    y = wine.target
    for c in (0, 1, 2):
        out.append({"name": f"UCI-Wine-c{c}", "stream": (y == c).astype(np.int64)})
    # UCI Iris: 3 classes -> 3 binary streams
    iris = load_iris()
    y = iris.target
    for c in (0, 1, 2):
        out.append({"name": f"UCI-Iris-c{c}", "stream": (y == c).astype(np.int64)})
    # OpenML Balance-Scale: drop 'B' (balanced), L=0, R=1
    try:
        d = _alarm_fetch_openml("balance-scale", version=1, timeout=60)
        y_str = d.target
        mask = (y_str == "L") | (y_str == "R")
        y_bin = (y_str[mask] == "R").astype(np.int64)
        out.append({"name": "OpenML-BalanceScale-LvsR", "stream": y_bin})
    except Exception as e:
        print(f"  [WARN] BalanceScale fetch failed: {e}; skipping")
    # OpenML Pima Diabetes
    try:
        d = _alarm_fetch_openml("diabetes", version=1, timeout=60)
        y_str = d.target
        if hasattr(y_str, "astype"):
            # 'tested_positive' / 'tested_negative'
            y_bin = np.array(["pos" in str(v).lower() for v in y_str], dtype=np.int64)
            out.append({"name": "OpenML-PimaDiabetes", "stream": y_bin})
    except Exception as e:
        print(f"  [WARN] Pima fetch failed: {e}; skipping")
    # Synthetic Bernoulli sanity
    rng_syn = np.random.default_rng(SEED)
    for p in (0.4, 0.5, 0.6):
        stream = rng_syn.binomial(1, p, size=1000).astype(np.int64)
        out.append({"name": f"Synth-Ber-{p:.2f}", "stream": stream, "p_true": p})
    return out


# ----------- sequential predictors ------------------------------------

def crp_best_logwealth(X: np.ndarray, grid: np.ndarray = COVER_GRID) -> tuple[float, float]:
    """Best constant-rebalanced-portfolio log-wealth on grid; returns (logW, p_best).

    For Ber(p_k) CRP on a binary stream of fair-odds bets: per-step bet
    fraction f_k = 2 p_k - 1 (positive bet on '1' if p_k > 0.5). Log-wealth
    = S log(1 + f_k) + (T - S) log(1 - f_k) where S = sum X.
    """
    T = len(X)
    S = int(X.sum())
    f = 2.0 * grid - 1.0
    # clip away |f|>=1
    f = np.clip(f, -0.999, 0.999)
    logW = S * np.log(1.0 + f) + (T - S) * np.log(1.0 - f)
    j = int(np.argmax(logW))
    return float(logW[j]), float(grid[j])


def kelly_logwealth_path(X: np.ndarray) -> np.ndarray:
    """Per-step cumulative log-wealth for Kelly e-process with Laplace MLE plug-in.

    Bet fraction at step t is f_t = 2 p_hat_t - 1 where p_hat_t is the
    Laplace-smoothed MLE from X_1..X_{t-1}. Log-wealth contribution at
    step t: X_t log(1 + f_t) + (1 - X_t) log(1 - f_t).
    """
    T = len(X)
    cum_S_prev = np.concatenate(([0.0], np.cumsum(X[:-1]).astype(float)))
    ts = np.arange(T)
    p_hat = (cum_S_prev + 1.0) / (ts + 2.0)
    f = 2.0 * p_hat - 1.0
    f = np.clip(f, -0.999, 0.999)
    contrib = X * np.log(1.0 + f) + (1 - X) * np.log(1.0 - f)
    return np.cumsum(contrib)


def cover_up_logwealth_path(X: np.ndarray, grid: np.ndarray = COVER_GRID) -> np.ndarray:
    """Cover universal portfolio over CRP grid.

    Each expert is CRP(p_k); we maintain Bayesian posterior weights w_k
    proportional to past wealth: w_k(t) = w_k(t-1) * exp(contrib_k(t)).
    Cover's UP plays the wealth-weighted average bet; equivalently, its
    log-wealth-at-T is

        log(sum_k w_k(0) * W_k(T)) = log(sum_k W_k(T) / K),

    with W_k(T) = (1+f_k)^{S_T} (1-f_k)^{T-S_T}. Per-step cumulative path
    requires running this sum at every t.
    """
    T = len(X)
    f = 2.0 * grid - 1.0
    f = np.clip(f, -0.999, 0.999)
    log_K = np.log(float(len(grid)))
    # log W_k(t) cumulative
    contrib_pp = np.log(1.0 + f)  # for X = 1
    contrib_mm = np.log(1.0 - f)  # for X = 0
    log_W_k = np.zeros(len(grid))  # length len(grid)
    out = np.empty(T)
    for t in range(T):
        if X[t]:
            log_W_k = log_W_k + contrib_pp
        else:
            log_W_k = log_W_k + contrib_mm
        out[t] = logsumexp(log_W_k) - log_K
    return out


def bayes_e_logwealth_path(X: np.ndarray) -> np.ndarray:
    """Bayesian e-process with uniform prior on Ber(p), p in [0, 1] (Beta(1,1)).

    log E_t = log(B(S_t + 1, t - S_t + 1)) + t log 2  (against Ber(0.5))
    But we want log-wealth, which under fair odds equals log e-value.
    """
    T = len(X)
    S = np.cumsum(X)
    ts = np.arange(1, T + 1)
    a = S + 1.0
    b = ts - S + 1.0
    return gammaln(a) + gammaln(b) - gammaln(a + b) + ts * np.log(2.0)


def hedge_logwealth_path(X: np.ndarray, eta: float, grid: np.ndarray = COVER_GRID) -> np.ndarray:
    """Hedge over the same Cover grid with learning rate eta.

    At step t, Hedge plays the eta-tempered posterior:
        p_k(t) = exp(eta * log W_k(t-1)) / Z(t)
    and bets the corresponding mixed CRP fraction.
    Cumulative log-wealth at step T = log( sum_k p_k(t) * gain_k(t) ).

    For eta = 1 this is exactly Cover's UP (Bayesian posterior); for
    eta != 1 it is the eta-tempered variant — the horizon-instability
    case.
    """
    T = len(X)
    f = 2.0 * grid - 1.0
    f = np.clip(f, -0.999, 0.999)
    log_K = np.log(float(len(grid)))
    contrib_pp = np.log(1.0 + f)
    contrib_mm = np.log(1.0 - f)
    log_W_k = np.zeros(len(grid))  # log wealth of each expert
    log_post = np.full(len(grid), -log_K)  # uniform initial posterior
    out = np.empty(T)
    log_wealth_player = 0.0
    for t in range(T):
        # Player's bet is wealth-weighted average:
        # log gain_t = log( sum_k exp(log_post[k]) * (1 + f_k if X_t else 1 - f_k) )
        if X[t]:
            log_gain = logsumexp(log_post + contrib_pp)
        else:
            log_gain = logsumexp(log_post + contrib_mm)
        log_wealth_player += log_gain
        out[t] = log_wealth_player
        # Update each expert's cumulative log-wealth
        if X[t]:
            log_W_k = log_W_k + contrib_pp
        else:
            log_W_k = log_W_k + contrib_mm
        # Update player's posterior at eta * log W_k
        unnorm = eta * log_W_k
        log_post = unnorm - logsumexp(unnorm)
    return out


# ----------- bootstrap-CI -----------------------------------------------

def bca_ci(samples: np.ndarray, alpha: float = 0.05, n_boot: int = 1000, rng: np.random.Generator | None = None) -> tuple[float, float]:
    if rng is None:
        rng = np.random.default_rng(SEED)
    samples = np.asarray(samples, dtype=float)
    n = len(samples)
    if n == 0:
        return float("nan"), float("nan")
    theta_hat = samples.mean()
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = samples[idx].mean(axis=1)
    prop = float(np.mean(boot < theta_hat))
    prop = float(np.clip(prop, 1e-9, 1.0 - 1e-9))
    z0 = norm.ppf(prop)
    jk = np.empty(n)
    s_sum = samples.sum()
    for i in range(n):
        jk[i] = (s_sum - samples[i]) / (n - 1)
    jk_mean = jk.mean()
    num = ((jk_mean - jk) ** 3).sum()
    denom = 6.0 * (((jk_mean - jk) ** 2).sum() ** 1.5 + 1e-300)
    a = num / denom
    z_lo = norm.ppf(alpha / 2.0)
    z_hi = norm.ppf(1.0 - alpha / 2.0)
    a_lo = norm.cdf(z0 + (z0 + z_lo) / (1.0 - a * (z0 + z_lo)))
    a_hi = norm.cdf(z0 + (z0 + z_hi) / (1.0 - a * (z0 + z_hi)))
    return float(np.quantile(boot, a_lo)), float(np.quantile(boot, a_hi))


def fit_loglog_slope(T_arr: np.ndarray, g_arr: np.ndarray) -> tuple[float, float]:
    mask = (g_arr > 0) & np.isfinite(g_arr)
    if mask.sum() < 3:
        return float("nan"), float("nan")
    x = np.log(T_arr[mask])
    y = np.log(g_arr[mask])
    A = np.vstack([x, np.ones_like(x)]).T
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(sol[0]), float(sol[1])


# ----------- per-dataset driver ----------------------------------------

def run_on_stream(stream: np.ndarray, n_reshuffles: int, master_rng: np.random.Generator) -> dict:
    T = len(stream)
    # CRP-best (in-hindsight) — invariant under reshufflings (sum X is invariant)
    crp_best_logW, p_best = crp_best_logwealth(stream)
    # For each reshuffle, compute predictor paths
    rng_local = master_rng
    cover_regret_at_T = np.empty(n_reshuffles)
    kelly_regret_at_T = np.empty(n_reshuffles)
    bayes_regret_at_T = np.empty(n_reshuffles)
    hedge_regret_at_T = {eta: np.empty(n_reshuffles) for eta in HEDGE_ETAS}
    # Path summary at original ordering, T-grid level
    orig_paths = {}
    for r in range(n_reshuffles):
        if r == 0:
            X = stream  # original ordering
        else:
            perm = rng_local.permutation(T)
            X = stream[perm]
        # CRP-best in-hindsight on permutation: same value (S is invariant)
        # but for hedge eta-tempered we still need to run it.
        cover_path = cover_up_logwealth_path(X)
        kelly_path = kelly_logwealth_path(X)
        bayes_path = bayes_e_logwealth_path(X)
        cover_regret_at_T[r] = crp_best_logW - cover_path[-1]
        kelly_regret_at_T[r] = crp_best_logW - kelly_path[-1]
        bayes_regret_at_T[r] = crp_best_logW - bayes_path[-1]
        for eta in HEDGE_ETAS:
            hp = hedge_logwealth_path(X, eta)
            hedge_regret_at_T[eta][r] = crp_best_logW - hp[-1]
        if r == 0:
            # Capture full regret-vs-T curves at original ordering
            # CRP-best truncated to t: best p for the first t samples
            # We compute it explicitly:
            S_cum = np.cumsum(X)
            crp_best_at_t = np.empty(T)
            ts = np.arange(1, T + 1, dtype=float)
            # vectorise across grid
            f_grid = np.clip(2.0 * COVER_GRID - 1.0, -0.999, 0.999)
            log1p = np.log(1.0 + f_grid)
            log1m = np.log(1.0 - f_grid)
            for t in range(T):
                logW_k = S_cum[t] * log1p + (t + 1 - S_cum[t]) * log1m
                crp_best_at_t[t] = float(logW_k.max())
            orig_paths["T"] = ts.tolist()
            orig_paths["crp_best_at_t"] = crp_best_at_t.tolist()
            orig_paths["cover_regret_path"] = (crp_best_at_t - cover_path).tolist()
            orig_paths["kelly_regret_path"] = (crp_best_at_t - kelly_path).tolist()
            orig_paths["bayes_regret_path"] = (crp_best_at_t - bayes_path).tolist()
            orig_paths["hedge_regret_path"] = {}
            for eta in HEDGE_ETAS:
                hp = hedge_logwealth_path(X, eta)
                orig_paths["hedge_regret_path"][str(eta)] = (crp_best_at_t - hp).tolist()
    # CIs on the regret-at-T distribution across reshuffles
    cover_ci = bca_ci(cover_regret_at_T, rng=rng_local)
    kelly_ci = bca_ci(kelly_regret_at_T, rng=rng_local)
    bayes_ci = bca_ci(bayes_regret_at_T, rng=rng_local)
    hedge_ci = {eta: bca_ci(hedge_regret_at_T[eta], rng=rng_local) for eta in HEDGE_ETAS}
    # log-log slope of Cover's regret-vs-T on original ordering
    cov_reg_path = np.array(orig_paths["cover_regret_path"])
    T_arr = np.array(orig_paths["T"])
    mask = (cov_reg_path > 0)
    slope_cover, intercept_cover = fit_loglog_slope(T_arr[mask], cov_reg_path[mask])
    return {
        "T": T,
        "p_best_crp": p_best,
        "crp_best_logwealth": float(crp_best_logW),
        "cover_regret_at_T_mean": float(cover_regret_at_T.mean()),
        "cover_regret_at_T_ci": list(cover_ci),
        "kelly_regret_at_T_mean": float(kelly_regret_at_T.mean()),
        "kelly_regret_at_T_ci": list(kelly_ci),
        "bayes_regret_at_T_mean": float(bayes_regret_at_T.mean()),
        "bayes_regret_at_T_ci": list(bayes_ci),
        "hedge_regret_at_T_mean": {str(eta): float(hedge_regret_at_T[eta].mean()) for eta in HEDGE_ETAS},
        "hedge_regret_at_T_ci": {str(eta): list(hedge_ci[eta]) for eta in HEDGE_ETAS},
        "cover_loglog_slope": float(slope_cover),
        "cover_loglog_intercept": float(intercept_cover),
        "kelly_le_cover_orig": bool(orig_paths["kelly_regret_path"][-1] <=
                                    orig_paths["cover_regret_path"][-1]),
        "paths_orig": orig_paths,
    }


def main() -> None:
    global OPENML_HOME
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=FOLDER / "data",
                    help="scikit-learn caches the OpenML datasets in <data-dir>/openml (default: data/)")
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the result is written; never results/")
    args = ap.parse_args()
    OPENML_HOME = args.data_dir / "openml"
    t0 = time.time()
    master_rng = np.random.default_rng(SEED)
    print("Loading datasets...")
    datasets = load_datasets()
    print(f"  -> {len(datasets)} streams")
    results = {"seed": SEED, "n_reshuffles": N_RESHUFFLES, "datasets": {}}
    for ds in datasets:
        name = ds["name"]
        stream = ds["stream"]
        print(f"  Running {name} (T={len(stream)})...")
        sub_rng = np.random.default_rng(master_rng.integers(0, 2**63 - 1))
        r = run_on_stream(stream, N_RESHUFFLES, sub_rng)
        results["datasets"][name] = r
    # The checks fixed before the run: Cover's log-log slope near 1, and Kelly's regret at most Cover's.
    pre_reg = {
        "n_datasets": len(datasets),
        "cover_loglog_slope_in_0p8_1p2": int(sum(
            1 for d in results["datasets"].values()
            if 0.8 <= d["cover_loglog_slope"] <= 1.2)),
        "kelly_le_cover_count": int(sum(
            1 for d in results["datasets"].values() if d["kelly_le_cover_orig"])),
        "cover_slopes": {name: results["datasets"][name]["cover_loglog_slope"] for name in results["datasets"]},
    }
    results["pre_reg"] = pre_reg
    results["wall_time_sec"] = time.time() - t0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{NAME}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"done in {results['wall_time_sec']:.1f}s")
    print(f"  Cover log-log slope in [0.8,1.2]: "
          f"{pre_reg['cover_loglog_slope_in_0p8_1p2']}/{pre_reg['n_datasets']}")
    print(f"  Kelly regret <= Cover regret at T: "
          f"{pre_reg['kelly_le_cover_count']}/{pre_reg['n_datasets']}")
    for name, d in results["datasets"].items():
        print(f"  {name:30s}  T={d['T']:4d}  "
              f"Cover regret={d['cover_regret_at_T_mean']:.3f}  "
              f"Kelly regret={d['kelly_regret_at_T_mean']:.3f}  "
              f"Cover slope={d['cover_loglog_slope']:+.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
