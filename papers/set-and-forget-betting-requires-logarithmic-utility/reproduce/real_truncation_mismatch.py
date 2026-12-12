r"""The truncation mismatch measured on real streams.

Writes ``real_truncation_mismatch.json`` and ``real_truncation_mismatch_cells.jsonl``, the stored
results ``real_truncation_mismatch.json`` and ``real_truncation_mismatch_cells.json`` in
``results/`` (the second holds the same rows under a ``cells`` key).

WHAT THIS MEASURES. Build a pricing-kernel martingale Z_0..Z_T and compare

  (a) the horizon-T optimizer            X*_T = I(y Z_T),   E[Z_T I(y Z_T)] = x
  (b) its time-t replication value       W^T_t = Z_t^{-1} E[Z_T X*_T | F_t]
  (c) the direct horizon-t optimizer     X*_t = I(y~_t Z_t), E[Z_t I(y~_t Z_t)] = x

  Mismatch_t := || W^T_t - X*_t ||_{L1}

which is exactly zero at every t for log and generically positive for non-log CRRA.

ON AN I.I.D. MARKET THE MISMATCH IS EXACTLY ZERO AT EVERY GAMMA. With Z a product of i.i.d.
factors and A := E[zeta^{a}], a := gamma/(gamma-1),

    W^T_t = x Z_t^{a-1} A^{T-t} / A^T = x Z_t^{a-1} A^{-t},
    X*_t  = x Z_t^{1/(gamma-1)} / A^t,

and a - 1 = 1/(gamma-1) identically, so W^T_t == X*_t for EVERY gamma: the myopic property of
Mossin and Hakansson. The mismatch is therefore a probe of non-i.i.d. structure, here the
volatility clustering of real markets. Accordingly:
  * the streams are real and in time order (never resampled), with a predictable
    volatility-regime state, so the one-step law depends on the state;
  * every stream is judged against a TIME-SHUFFLE PERMUTATION NULL of itself.

THE PERMUTATION NULL. With a few hundred observations split over 4 states x 9 bins, the per-state
empirical laws differ by sampling noise, which makes spurious state dependence, so the raw defect
has a noise floor. Time-shuffling the SAME series destroys temporal dependence while keeping the
marginal law and the sample size, and repeats the state construction and estimation on each
shuffle. A stream's defect is compared with its own null, with a permutation p-value. The log zero
is structural: M_0 == 1 identically, so it reads at float64 roundoff on real and shuffled streams
alike.

THE PRICING KERNEL IS THE LOG-OPTIMAL NUMERAIRE. Per state s let pi*(s) be the log-optimal
(Kelly) fraction, N_t = 1 + pi*(s_t)(R_t - 1) the one-step numeraire and zeta_t = 1/N_t. The
Kelly first-order condition E[(R-1)/N | s] = 0 gives

    E[zeta | s] = E[(N - pi(R-1))/N | s] = 1 - pi E[(R-1)/N | s] = 1

so Z_t = prod zeta is a martingale by construction. The state s_t is measurable with respect to
the returns strictly before t, so the martingale property holds step by step. Each kernel factor
is normalized per state to conditional mean one; the largest change this makes is recorded.

EVERYTHING IS COMPUTED IN CLOSED FORM. With the regime chain discretized to K states and the
within-state return law to B bins, define

    G_a[s,s'] := sum_bins p(bin|s) zeta(s,bin)^a P(s'|s,bin),
    M_a(.,k)  := G_a^k 1     so   E[Z_T^a | F_t] = Z_t^a M_a(s_t, T-t).

The RELATIVE defect is then a ratio in which Z cancels,

    W^T_t / X*_t = M_a(s_t, T-t) * M_a(s_0, t) / M_a(s_0, T),

so it needs no Monte-Carlo estimate and cannot overflow. The absolute L1 defect comes from the
same recursion carrying the state indicator. Log is not special-cased: it is gamma = 0, giving
a = 0, hence G_0 = P stochastic, M_0 == 1 and the ratio identically 1, computed by the same code
path as every other gamma.

The streams: one-minute bars of EUR/USD and USD/JPY for 2023 from HistData.com, the hourly
series of the M4 competition, and two binary streams read as even-odds bets (gross return 2 on
the event, 0 off it): recurrence in the colon trial, in patient-id order, and the visit label of
the Criteo subsample, in file order. ``data/fetch_data.py`` writes or describes each file.

Run from this folder's parent: ``python reproduce/real_truncation_mismatch.py --out-dir <dir>``.
It needs numpy and pandas; ``--smoke`` runs a reduced configuration.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from eprocess_common import jsonable, write_cells

FOLDER = Path(__file__).resolve().parents[1]
NAME = "real_truncation_mismatch"
# The two binary streams; the headline counts them apart from the three time series.
BINARY_STREAMS = ("colon", "criteo")
CRITEO_KIND = (
    "no control reading: row order not exchangeable (treatment-arm blocks); both "
    "outcomes in one bin in every state, so the defect at every gamma equals the log "
    "defect, zero in exact arithmetic")

_EPS = 1e-15


@dataclass
class RunConfig:
    gammas: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, -1.0, 1.5)
    n_states: int = 4              # volatility regimes (quantile-binned)
    n_bins: int = 9                # within-state return bins (quantile)
    vol_window: int = 60           # trailing window defining the regime
    horizon: int = 512             # T for the truncation ladder
    n_trunc: int = 24              # number of t' points on a log grid
    max_bars: int = 400_000        # per FX pair cap (kept CPU-cheap)
    pi_cap: float = 0.95           # leverage cap on the Kelly fraction
    n_perm: int = 200              # time-shuffle permutation null draws
    seed: int = 20260909
    smoke: bool = False
    streams: tuple[str, ...] = field(default_factory=lambda: (
        "fx_eurusd", "fx_usdjpy", "m4_hourly", "colon", "criteo"))

    @classmethod
    def smoke_cfg(cls) -> "RunConfig":
        return cls(horizon=64, n_trunc=8, max_bars=20_000, n_perm=20, smoke=True,
                   gammas=(0.0, 0.5), streams=("fx_eurusd", "colon"))


# --------------------------------------------------------------------------- #
# Real loaders -> a gross-return stream in TIME ORDER (never resampled).       #
# --------------------------------------------------------------------------- #


def _fx_returns(path: Path, max_bars: int) -> np.ndarray:
    import pandas as pd
    df = pd.read_csv(path, sep=";", header=None,
                     names=["ts", "open", "high", "low", "close", "vol"])
    close = df["close"].to_numpy(np.float64)[:max_bars]
    close = close[np.isfinite(close) & (close > 0)]
    return close[1:] / close[:-1]


def _m4_returns(max_bars: int, data_dir: Path) -> np.ndarray:
    import pandas as pd
    df = pd.read_csv(data_dir / "M4_Hourly-train.csv")
    vals = df.iloc[:, 1:].to_numpy(np.float64)
    out = []
    for row in vals:
        r = row[np.isfinite(row)]
        if r.size < 200 or np.any(r <= 0):
            continue
        out.append(r[1:] / r[:-1])
        if sum(x.size for x in out) >= max_bars:
            break
    return np.concatenate(out)[:max_bars]


def _binary_market(y: np.ndarray) -> np.ndarray:
    """A binary outcome stream as an even-odds market: R = 2 on the event, 0 off.

    Kelly on this market is the classic horse-race bet.  The colon stream, sorted by
    patient id and not blocked by arm, is exchangeable.  The Criteo subsample is not: it
    is stored in treatment-arm blocks.
    """
    return np.where(y > 0.5, 2.0, 0.0)


def load_streams(cfg: RunConfig, data_dir: Path) -> dict[str, dict]:
    import pandas as pd
    out: dict[str, dict] = {}
    if "fx_eurusd" in cfg.streams:
        out["fx_eurusd"] = {
            "R": _fx_returns(data_dir / "DAT_ASCII_EURUSD_M1_2023.csv", cfg.max_bars),
            "source": "HistData EUR/USD 1-minute bars, 2023",
            "kind": "non-iid (real time series)"}
    if "fx_usdjpy" in cfg.streams:
        out["fx_usdjpy"] = {
            "R": _fx_returns(data_dir / "DAT_ASCII_USDJPY_M1_2023.csv", cfg.max_bars),
            "source": "HistData USD/JPY 1-minute bars, 2023",
            "kind": "non-iid (real time series)"}
    if "m4_hourly" in cfg.streams:
        out["m4_hourly"] = {
            "R": _m4_returns(cfg.max_bars, data_dir),
            "source": "M4 forecasting competition, Hourly train split",
            "kind": "non-iid (real time series)"}
    if "colon" in cfg.streams:
        df = pd.read_csv(data_dir / "colon_rct.csv")
        rec = df[df["etype"] == 1].sort_values("id")
        out["colon"] = {
            "R": _binary_market(rec["status"].to_numpy(np.float64)),
            "source": "Colon adjuvant-chemotherapy RCT (survival::colon)",
            "kind": "IID NEGATIVE CONTROL (exchangeable patients)"}
    if "criteo" in cfg.streams:
        # The subsample is stored in treatment-arm blocks (7 runs of the treatment column in
        # 300,000 rows; visit rate 0.024 -> 0.087 across the file), so its row order is not
        # exchangeable; and its visit rate is below 1/n_bins in every regime state, so
        # build_chain puts both outcomes in one bin.
        cr = pd.read_csv(data_dir / "criteo_uplift_subset.csv")
        out["criteo"] = {
            "R": _binary_market(cr["visit"].to_numpy(np.float64)),
            "source": "Criteo Uplift Prediction Dataset v2.1 (subset), visit endpoint",
            "kind": CRITEO_KIND}
    return out


# --------------------------------------------------------------------------- #
# Regime state + per-state Kelly numeraire.                                    #
# --------------------------------------------------------------------------- #


def regime_states(R: np.ndarray, window: int, K: int) -> np.ndarray:
    """Predictable volatility regime: bucket of the trailing realized vol of the
    returns STRICTLY BEFORE t, so s_t is F_{t-1}-measurable and the numeraire
    martingale property holds step by step."""
    x = np.log(np.maximum(R, _EPS))
    T = x.size
    csum = np.cumsum(np.concatenate(([0.0], x)))
    csq = np.cumsum(np.concatenate(([0.0], x * x)))
    lo = np.maximum(np.arange(T) - window, 0)
    hi = np.arange(T)                                  # exclusive of t itself
    n = np.maximum(hi - lo, 1)
    mean = (csum[hi] - csum[lo]) / n
    var = np.maximum((csq[hi] - csq[lo]) / n - mean ** 2, 0.0)
    vol = np.sqrt(var)
    warm = vol[window:] if vol.size > window else vol
    qs = np.quantile(warm[warm > 0], np.linspace(0, 1, K + 1)[1:-1]) if np.any(warm > 0) \
        else np.array([])
    return np.searchsorted(qs, vol).astype(int)


def kelly_on_binned(Rb: np.ndarray, pb: np.ndarray, cap: float) -> float:
    """argmax_pi sum_b pb_b log(1 + pi (Rb_b - 1)) by golden section.

    Solved on the BINNED law -- the same law that defines zeta -- so the Kelly
    first-order condition, and hence E[zeta|s] = 1, holds to machine precision on
    the discretized chain rather than only in the continuum.  (Solving on the raw
    returns instead leaves an O(1e-3) kernel drift, which is not a martingale and
    shows up as a spurious nonzero mismatch AT LOG -- fabricating the very effect
    this experiment is testing for.)
    """
    y = Rb - 1.0
    keep = pb > 0
    y, pb = y[keep], pb[keep]
    if y.size == 0 or np.allclose(y, 0.0):
        return 0.0
    lo, hi = -cap, cap
    if y.max() > 0:
        lo = max(lo, -1.0 / y.max() + 1e-12)
    if y.min() < 0:
        hi = min(hi, -1.0 / y.min() - 1e-12)
    if not (hi > lo):
        return 0.0

    def f(p):
        return float(np.sum(pb * np.log(np.maximum(1.0 + p * y, _EPS))))

    gr = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    for _ in range(120):
        if f(c) < f(d):
            a = c
        else:
            b = d
        c, d = b - gr * (b - a), a + gr * (b - a)
        if b - a < 1e-14:
            break
    return 0.5 * (a + b)


def build_chain(R: np.ndarray, s: np.ndarray, cfg: RunConfig) -> dict:
    """Discretize to (state, return-bin) and build everything the recursion needs:
    the within-state bin law, the per-state Kelly numeraire, the one-step kernel
    zeta(s,bin), and P(s'|s,bin)."""
    K, B = cfg.n_states, cfg.n_bins
    pi = np.zeros(K)
    zeta = np.ones((K, B))
    pbin = np.zeros((K, B))
    Rrep = np.ones((K, B))
    Pnext = np.zeros((K, B, K))
    s_next = np.concatenate((s[1:], s[-1:]))

    for k in range(K):
        idx = np.flatnonzero(s == k)
        if idx.size < 5 * B:
            pbin[k] = 1.0 / B
            Pnext[k, :, k] = 1.0
            continue
        Rk = R[idx]
        edges = np.quantile(Rk, np.linspace(0, 1, B + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        which = np.clip(np.searchsorted(edges, Rk, side="right") - 1, 0, B - 1)
        cnt = np.bincount(which, minlength=B).astype(np.float64)
        pbin[k] = cnt / idx.size
        sums = np.bincount(which, weights=Rk, minlength=B)
        Rrep[k] = np.where(cnt > 0, sums / np.maximum(cnt, 1.0), 1.0)
        pi[k] = kelly_on_binned(Rrep[k], pbin[k], cfg.pi_cap)
        zeta[k] = 1.0 / np.maximum(1.0 + pi[k] * (Rrep[k] - 1.0), _EPS)
        for b in range(B):
            m = which == b
            if not m.any():
                Pnext[k, b, k] = 1.0
                continue
            nb = np.bincount(s_next[idx[m]], minlength=K).astype(np.float64)
            Pnext[k, b] = nb / max(nb.sum(), 1.0)

    ez = (pbin * zeta).sum(axis=1)
    drift_before = float(np.max(np.abs(ez - 1.0)))
    zeta = zeta / np.maximum(ez, _EPS)[:, None]     # belt-and-braces; drift ~1e-16
    ez_after = (pbin * zeta).sum(axis=1)

    # stationary distribution of the state chain, for the population statistic
    P = np.einsum("kb,kbj->kj", pbin, Pnext)
    w = np.ones(K) / K
    for _ in range(2000):
        w2 = w @ P
        ssum = w2.sum()
        w2 = w2 / ssum if ssum > 0 else np.ones(K) / K
        if np.max(np.abs(w2 - w)) < 1e-15:
            w = w2
            break
        w = w2
    return {
        "pi": pi, "zeta": zeta, "pbin": pbin, "Pnext": Pnext, "P": P, "stat": w,
        "kernel_drift_before_renorm": drift_before,
        "kernel_drift_after_renorm": float(np.max(np.abs(ez_after - 1.0))),
        "state_counts": np.bincount(s, minlength=K).tolist(),
    }


def G_matrix(chain: dict, a: float) -> np.ndarray:
    """G_a[s,s'] = sum_bins p(bin|s) zeta(s,bin)^a P(s'|s,bin)."""
    w = chain["pbin"] * np.power(np.maximum(chain["zeta"], _EPS), a)   # (K,B)
    return np.einsum("kb,kbj->kj", w, chain["Pnext"])


def M_ladder(G: np.ndarray, kmax: int) -> np.ndarray:
    """M[k] = G^k 1, for k = 0..kmax.  Shape (kmax+1, K)."""
    K = G.shape[0]
    out = np.ones((kmax + 1, K))
    for k in range(1, kmax + 1):
        out[k] = G @ out[k - 1]
    return out


# --------------------------------------------------------------------------- #
# One cell = one (stream, gamma).                                              #
# --------------------------------------------------------------------------- #


def defect_profile(chain: dict, gamma: float, cfg: RunConfig) -> dict:
    """The truncation defect for one (chain, gamma), as a DETERMINISTIC population
    quantity -- no path sampling, no Monte-Carlo divergence estimate.

    W^T_t / X*_t = M_a(s_t, T-t) * M_a(s_0, t) / M_a(s_0, T)   (Z cancels exactly)

    averaged over the stationary state law.  At gamma = 0 the exponent a is 0, so
    G_0 = P is stochastic, M_0 == 1 and the ratio is identically 1: the log zero
    is produced by the SAME code path as every other gamma, never special-cased.
    """
    T = cfg.horizon
    a = 0.0 if gamma == 0.0 else gamma / (gamma - 1.0)     # psi exponent
    b = -1.0 if gamma == 0.0 else 1.0 / (gamma - 1.0)      # I(.) exponent
    M_a = M_ladder(G_matrix(chain, a), T)                  # (T+1, K)
    w = chain["stat"]
    ts = sorted(set(np.unique(np.geomspace(1, T - 1, cfg.n_trunc).astype(int)).tolist()))

    # E_{s_0 ~ stationary}[ M_a(s_0, .) ] enters as the normaliser; use the
    # stationary average so the statistic does not depend on an arbitrary start.
    MT = float(w @ M_a[T])
    rel_by_t = {}
    for t in ts:
        Mt = float(w @ M_a[t])
        ratio = M_a[T - t, :] * Mt / max(MT, _EPS)
        rel_by_t[t] = float(np.sum(w * np.abs(ratio - 1.0)))

    # Exact L1 defect, carried through the b-weighted recursion and NORMALISED by
    # E[X*_t].  The normalisation is not cosmetic: G_b is weighted by zeta^b, which
    # for b < 0 is the numeraire itself, so E[Z_t^b] GROWS exponentially in t.  An
    # unnormalised sum therefore multiplies a penalty that is exactly zero at log by
    # a factor of order E[N]^t, and float64 roundoff in that zero is amplified into a
    # spurious ~3e-6 "defect" AT LOG -- the very effect this experiment tests for.
    # Dividing by sum(cur) = E[Z_t^b]/x * M_a(s_0,t) turns the statistic into
    # E|W^T_t - X*_t| / E[X*_t], which is scale-free and roundoff-stable.
    G_b = G_matrix(chain, b)
    cur = w.copy()
    l1_by_t, k = {}, 0
    for t in ts:
        while k < t:
            cur = cur @ G_b
            k += 1
        Mt = float(w @ M_a[t])
        pen = np.abs(M_a[T - t, :] / max(MT, _EPS) - 1.0 / max(Mt, _EPS))
        denom = float(np.sum(cur)) / max(Mt, _EPS)
        l1_by_t[t] = float(np.sum(cur * pen) / max(denom, _EPS))

    vals = np.array([rel_by_t[t] for t in ts])
    return {
        "a_exponent": float(a), "b_exponent": float(b),
        "rel_by_t": {str(t): rel_by_t[t] for t in ts},
        "l1_by_t": {str(t): l1_by_t[t] for t in ts},
        "rel_mean": float(vals.mean()), "rel_max": float(vals.max()),
        "l1_max": float(max(l1_by_t.values())),
    }


def chain_for(R: np.ndarray, cfg: RunConfig) -> dict:
    s = regime_states(R, cfg.vol_window, cfg.n_states)
    return build_chain(R, s, cfg)


def run(cfg: RunConfig, data_dir: Path) -> dict:
    t0 = time.time()
    streams = load_streams(cfg, data_dir)
    rng = np.random.default_rng(cfg.seed)
    cells, chains = [], {}

    for name, meta in streams.items():
        R = meta["R"]
        chain = chain_for(R, cfg)
        chains[name] = chain
        # --- permutation null: shuffle TIME, keep the marginal law, the sample
        #     size, the state construction and hence the estimation noise ------ #
        null = {g: [] for g in cfg.gammas}
        for _ in range(cfg.n_perm):
            Rp = R[rng.permutation(R.size)]
            cp = chain_for(Rp, cfg)
            for g in cfg.gammas:
                null[g].append(defect_profile(cp, g, cfg)["rel_max"])

        for g in cfg.gammas:
            prof = defect_profile(chain, g, cfg)
            nd = np.asarray(null[g], dtype=np.float64)
            obs = prof["rel_max"]
            # one-sided permutation p-value with the standard +1 correction
            pval = float((1.0 + np.sum(nd >= obs)) / (nd.size + 1.0))
            # At log the defect is structurally zero, so observed AND null both sit
            # at float64 roundoff and the permutation p-value compares noise with
            # noise.  Flag it rather than report a meaningless number.
            roundoff = bool(max(obs, float(nd.mean())) < 1e-12)
            cells.append({
                "cell_id": f"{name}_gamma{g:g}",
                "config": {"stream": name, "gamma": float(g), "horizon": cfg.horizon,
                           "a_exponent": prof["a_exponent"],
                           "b_exponent": prof["b_exponent"],
                           "n_states": cfg.n_states, "n_bins": cfg.n_bins,
                           "vol_window": cfg.vol_window, "n_perm": cfg.n_perm},
                "measurements": {
                    "stream": name, "gamma": float(g), "kind": meta["kind"],
                    "rel_defect_mean": prof["rel_mean"],
                    "rel_defect_max": obs,
                    "rel_defect_by_t": prof["rel_by_t"],
                    "l1_defect_by_t": prof["l1_by_t"],
                    "l1_defect_max": prof["l1_max"],
                    "perm_null_mean": float(nd.mean()),
                    "perm_null_q95": float(np.quantile(nd, 0.95)),
                    "perm_null_max": float(nd.max()),
                    "excess_over_null_q95": float(obs - np.quantile(nd, 0.95)),
                    "ratio_to_null_mean": float(obs / max(nd.mean(), 1e-300)),
                    "perm_pvalue": None if roundoff else pval,
                    "at_float64_roundoff": roundoff,
                    "exceeds_own_noise_floor": bool((not roundoff) and pval <= 0.05),
                    "kernel_drift_after_renorm": chain["kernel_drift_after_renorm"],
                    "kelly_fraction_by_state": chain["pi"].tolist(),
                },
                "wall_s": 0.0, "exit_status": "ok",
            })

    by_stream: dict[str, dict] = {}
    for c in cells:
        m = c["measurements"]
        by_stream.setdefault(m["stream"], {})[f"{m['gamma']:g}"] = {
            "rel_max": m["rel_defect_max"], "null_mean": m["perm_null_mean"],
            "null_q95": m["perm_null_q95"], "p": m["perm_pvalue"],
            "roundoff": m["at_float64_roundoff"], "l1_max": m["l1_defect_max"]}

    ZERO = 1e-9
    log_rows = [c for c in cells if c["measurements"]["gamma"] == 0.0]
    nonlog = [c for c in cells if c["measurements"]["gamma"] != 0.0]
    real = [c for c in nonlog if c["measurements"]["stream"] not in BINARY_STREAMS]
    binary = [c for c in nonlog if c["measurements"]["stream"] in BINARY_STREAMS]
    log_max = max((c["measurements"]["rel_defect_max"] for c in log_rows), default=float("nan"))
    log_l1 = max((c["measurements"]["l1_defect_max"] for c in log_rows), default=float("nan"))

    out = {
        "smoke": bool(cfg.smoke),
        "substitution_flag": False,
        "provenance": {
            "streams": {n: {"source": m["source"], "kind": m["kind"],
                            "n_steps": int(m["R"].size),
                            "state_counts": chains[n]["state_counts"],
                            "kernel_drift_before_renorm":
                                chains[n]["kernel_drift_before_renorm"],
                            "kernel_drift_after_renorm":
                                chains[n]["kernel_drift_after_renorm"]}
                        for n, m in streams.items()},
            "construction": (
                "real streams: fx and m4 returns in time order; the binary outcomes of colon "
                "(patient-id order) and criteo (file order) read as even-odds bets, gross return "
                "2 or 0; predictable trailing-volatility regime state; per-state Kelly fraction "
                "solved on the binned law within the leverage cap; kernel factor = reciprocal of "
                "the resulting one-step numeraire, normalized per state to conditional mean one "
                "(kernel_drift_before_renorm is the largest per-state change this makes); on "
                "criteo both outcomes fall in one bin in every state, so its Kelly fraction sits "
                "at the cap and its normalized kernel is constant, not the reciprocal of the "
                "numeraire; conditional expectations in closed form via G_a^k, no Monte-Carlo "
                "estimation"),
            "null": (
                "time-shuffle permutation of the SAME series: destroys temporal dependence, keeps "
                "the marginal law and sample size exactly, and repeats the state construction and "
                "estimation on each shuffle"),
        },
        "config": {"gammas": list(cfg.gammas), "horizon": cfg.horizon,
                   "n_states": cfg.n_states, "n_bins": cfg.n_bins,
                   "vol_window": cfg.vol_window, "max_bars": cfg.max_bars,
                   "pi_cap": cfg.pi_cap, "n_perm": cfg.n_perm, "seed": cfg.seed},
        "defect_by_stream_by_gamma": by_stream,
        "headline": {
            "log_rel_defect_max_over_streams": float(log_max),
            "log_l1_defect_max_over_streams": float(log_l1),
            "log_is_exactly_zero": bool(log_max <= ZERO and log_l1 <= ZERO),
            "log_all_at_float64_roundoff": bool(all(
                c["measurements"]["at_float64_roundoff"] for c in log_rows)),
            "n_nonlog_real_cells": len(real),
            "n_nonlog_real_exceeding_own_null": int(sum(
                c["measurements"]["exceeds_own_noise_floor"] for c in real)),
            "nonlog_real_min_ratio_to_null": float(min(
                (c["measurements"]["ratio_to_null_mean"] for c in real),
                default=float("nan"))),
            "n_colon_and_criteo_cells": len(binary),
            "n_colon_and_criteo_exceeding_own_null": int(sum(
                c["measurements"]["exceeds_own_noise_floor"] for c in binary)),
        },
        "wall_time_sec": round(time.time() - t0, 2),
    }

    out["_cells"] = jsonable(cells)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=FOLDER / "data",
                    help="folder holding the HistData, M4, colon and Criteo files (default: data/)")
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the results are written; never results/")
    ap.add_argument("--smoke", action="store_true", help="a reduced configuration, for a quick check")
    a = ap.parse_args()
    cfg = RunConfig.smoke_cfg() if a.smoke else RunConfig()
    res = run(cfg, a.data_dir)
    pub = {k: v for k, v in res.items() if k != "_cells"}
    pub["per_cell"] = res["_cells"]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{NAME}{'_smoke' if a.smoke else ''}"
    (a.out_dir / f"{stem}.json").write_text(json.dumps(jsonable(pub), indent=2) + "\n")
    n_rows = write_cells(a.out_dir / f"{stem}_cells.jsonl", res["_cells"], smoke=a.smoke)
    h = res["headline"]
    print(f"done in {res['wall_time_sec']}s (smoke={a.smoke})")
    for sname, row in res["defect_by_stream_by_gamma"].items():
        sp = res["provenance"]["streams"][sname]
        print(f"\n  {sname}  [{sp['kind'][:60]}]  n={sp['n_steps']}  "
              f"kernel drift {sp['kernel_drift_after_renorm']:.1e}")
        print(f"      {'gamma':>6} {'defect':>12} {'shuffle null':>13} "
              f"{'null q95':>11} {'x null':>9} {'perm p':>8}")
        for g, v in row.items():
            tag = "   <-- log" if float(g) == 0.0 else ""
            if v["roundoff"]:
                print(f"      {g:>6} {v['rel_max']:>12.4e} {v['null_mean']:>13.4e} "
                      f"{v['null_q95']:>11.4e} {'--':>9} {'roundoff':>8}{tag}")
            else:
                print(f"      {g:>6} {v['rel_max']:>12.4e} {v['null_mean']:>13.4e} "
                      f"{v['null_q95']:>11.4e} "
                      f"{v['rel_max']/max(v['null_mean'],1e-300):>9.2f} "
                      f"{v['p']:>8.4f}{tag}")
    print(f"\n    log rel-defect max over streams   : {h['log_rel_defect_max_over_streams']:.3e}")
    print(f"    log L1-defect  max over streams   : {h['log_l1_defect_max_over_streams']:.3e}")
    print(f"    log exactly zero (<=1e-9)         : {h['log_is_exactly_zero']}")
    print(f"    non-log time-series cells above their own null: "
          f"{h['n_nonlog_real_exceeding_own_null']}/{h['n_nonlog_real_cells']} "
          f"(min ratio to null mean {h['nonlog_real_min_ratio_to_null']:.2f}x)")
    print(f"    non-log colon and Criteo cells above their own null: "
          f"{h['n_colon_and_criteo_exceeding_own_null']}/{h['n_colon_and_criteo_cells']}")
    print(f"wrote {a.out_dir / (stem + '.json')} and {n_rows} rows to {a.out_dir / (stem + '_cells.jsonl')}")


if __name__ == "__main__":
    main()
