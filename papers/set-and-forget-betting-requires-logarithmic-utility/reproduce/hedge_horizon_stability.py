r"""The horizon-stability gap of exponential weights on real expert-advice streams.

Writes ``hedge_horizon_stability.json``, the stored result of the same name in ``results/``.

At the learning rate eta = 1, exponential weights (Hedge, softmax) over a panel of forecasters is
the Bayes posterior mixture. This script measures, on prediction with expert advice, whether
eta = 1 minimizes the horizon-stability gap

  g_eta(T, T') := | T^{-1} V_eta(T) - T'^{-1} V_eta(T') |,

where V_eta is the cumulative log-value (negative cumulative log-loss) of the eta-strategy. Each
series reports its worst-pair gap over a logarithmic grid of truncations (T, T'); the script
reports the mean gap per eta with a moving-block bootstrap interval over series, the eta that
minimizes it, and the coincidence of the eta = 1 play with the Bayes mixture.

The data are the hourly series of the M4 Forecasting Competition (Makridakis, Spiliotis and
Assimakopoulos, 2020), ``data/M4_Hourly-train.csv`` (``data/fetch_data.py m4``). Each series
carries a panel of standard one-step forecasters as the experts.

Run from this folder's parent: ``python reproduce/hedge_horizon_stability.py --out-dir <dir>``. It
needs numpy and pandas; ``--smoke`` runs a reduced configuration.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from eprocess_common import (
    block_bootstrap_mean,
    jsonable,
    log_steps,
)

FOLDER = Path(__file__).resolve().parents[1]
NAME = "hedge_horizon_stability"
DATA = FOLDER / "data"  # main() sets it from --data-dir

ETAS: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0)
SEASON = 24  # hourly seasonality


@dataclass
class RunConfig:
    n_series: int = 200          # M4 Hourly series used (the first 200)
    etas: tuple[float, ...] = ETAS
    burn_in: int = 48            # warm-up before scoring (experts need history)
    n_boot: int = 2_000
    seed: int = 42
    smoke: bool = False

    @classmethod
    def smoke_cfg(cls) -> RunConfig:
        return cls(n_series=8, etas=(0.1, 1.0, 5.0), n_boot=200, smoke=True)


# --------------------------------------------------------------------------- #
# Real-data loader.                                                           #
# --------------------------------------------------------------------------- #


def load_m4_hourly(cfg: RunConfig) -> list[np.ndarray]:
    import pandas as pd

    df = pd.read_csv(DATA / "M4_Hourly-train.csv")
    series = []
    for i in range(min(cfg.n_series, df.shape[0])):
        v = df.iloc[i, 1:].to_numpy(dtype=np.float64)
        v = v[~np.isnan(v)]
        if v.size > cfg.burn_in + 64:
            series.append(v)
    return series


# --------------------------------------------------------------------------- #
# Expert panel: standard one-step forecasters.                               #
# --------------------------------------------------------------------------- #


def expert_forecasts(y: np.ndarray) -> tuple[np.ndarray, list[str]]:
    r"""One-step-ahead point forecasts f[a, t] = prediction of y[t] from y[:t].

    A panel of standard forecasters (the "experts" of prediction-with-expert-
    advice): naive, seasonal-naive (lag-24), drift, several moving averages, and
    simple exponential smoothing at several rates.  All causal (use only y[:t]).
    """
    T = y.size
    preds: list[np.ndarray] = []
    names: list[str] = []

    # naive: y[t-1]
    naive = np.empty(T)
    naive[0] = y[0]
    naive[1:] = y[:-1]
    preds.append(naive)
    names.append("naive")

    # seasonal naive: y[t-SEASON]
    sn = np.empty(T)
    for t in range(T):
        sn[t] = y[t - SEASON] if t >= SEASON else y[max(0, t - 1)]
    preds.append(sn)
    names.append("snaive24")

    # drift: y[t-1] + (y[t-1]-y[0])/t
    drift = np.empty(T)
    drift[0] = y[0]
    for t in range(1, T):
        drift[t] = y[t - 1] + (y[t - 1] - y[0]) / max(t, 1)
    preds.append(drift)
    names.append("drift")

    # moving averages
    for w in (3, 6, 12, 24):
        ma = np.empty(T)
        csum = np.concatenate(([0.0], np.cumsum(y)))
        for t in range(T):
            lo = max(0, t - w)
            ma[t] = (csum[t] - csum[lo]) / max(t - lo, 1) if t > 0 else y[0]
        preds.append(ma)
        names.append(f"ma{w}")

    # simple exponential smoothing at several alphas (vectorized via recursion)
    for al in (0.1, 0.3, 0.6):
        ses = np.empty(T)
        ses[0] = y[0]
        level = y[0]
        for t in range(1, T):
            ses[t] = level
            level = al * y[t] + (1 - al) * level
        preds.append(ses)
        names.append(f"ses{al:g}")

    return np.vstack(preds), names


# --------------------------------------------------------------------------- #
# Hedge / softmax over experts with Gaussian predictive density.             #
# --------------------------------------------------------------------------- #


def run_series(y: np.ndarray, eta: float, burn_in: int, scale: float) -> dict:
    r"""Run exponential-weights Hedge at temperature eta over the expert panel.

    Each expert's point forecast is read as a Gaussian predictive density
    N(f_a[t], scale^2); per-step log-loss of expert a is
       l_a[t] = 0.5*((y[t]-f_a[t])/scale)^2 + 0.5*log(2*pi*scale^2).
    Hedge weight w_a propto exp(eta * S_a) with S_a = -cumulative loss.  The
    mixture log-value V_eta(t) = sum_{s<=t} log( sum_a w_a[s] * dens_a(y[s]) )
    is the negative cumulative log-loss of the mixture predictor.

    At eta=1 the weights are exactly the Bayes posterior over experts under a
    uniform prior, so the eta=1 mixture density is the Bayes posterior-mixture
    predictive density (the coincidence check).
    """
    F, _ = expert_forecasts(y)
    N, T = F.shape
    resid = (y[None, :] - F) / scale
    log_dens = -0.5 * resid ** 2 - 0.5 * np.log(2 * np.pi * scale ** 2)  # [N, T]
    loss = -log_dens  # per-step per-expert log-loss

    log_w = np.zeros(N)  # log weights (unnormalized); start uniform
    cum_S = np.zeros(N)  # cumulative negative loss per expert
    V = np.zeros(T)      # cumulative mixture log-value
    weight_entropy = np.zeros(T)
    cumV = 0.0
    # also track the Bayes posterior-mixture log-value (eta=1 reference)
    for t in range(T):
        # current normalized mixture weights
        m = log_w.max()
        w = np.exp(log_w - m)
        w /= w.sum()
        # mixture predictive log-density at y[t]: logsumexp_a log w_a + log_dens_a[t]
        terms = np.log(np.maximum(w, 1e-300)) + log_dens[:, t]
        mt = terms.max()
        log_mix = mt + np.log(np.sum(np.exp(terms - mt)))
        cumV += log_mix
        V[t] = cumV
        # entropy of weights (collapse diagnostic)
        weight_entropy[t] = float(-np.sum(w * np.log(np.maximum(w, 1e-300))))
        # update cumulative scores and Hedge weights
        cum_S += -loss[:, t]
        log_w = eta * cum_S  # exponential weights at temperature eta

    return {
        "eta": float(eta),
        "V": V,                      # cumulative log-value trace
        "weight_entropy_final": float(weight_entropy[-1]),
        "n_experts": int(N),
        "scale": float(scale),
    }


def bayes_mixture_logvalue(y: np.ndarray, scale: float) -> np.ndarray:
    r"""Bayes posterior-mixture predictive cumulative log-value under a uniform
    prior over the SAME expert panel (the eta=1 coincidence reference).

    Posterior weight propto product of past predictive densities == exp(sum past
    log_dens) == exp(cum_S) with S = -loss; i.e. exactly the eta=1 Hedge weights.
    """
    F, _ = expert_forecasts(y)
    N, T = F.shape
    resid = (y[None, :] - F) / scale
    log_dens = -0.5 * resid ** 2 - 0.5 * np.log(2 * np.pi * scale ** 2)
    log_post = np.zeros(N)
    V = np.zeros(T)
    cumV = 0.0
    for t in range(T):
        m = log_post.max()
        w = np.exp(log_post - m)
        w /= w.sum()
        terms = np.log(np.maximum(w, 1e-300)) + log_dens[:, t]
        mt = terms.max()
        cumV += mt + np.log(np.sum(np.exp(terms - mt)))
        V[t] = cumV
        log_post += log_dens[:, t]
    return V


def horizon_stability_gap(V: np.ndarray, burn_in: int) -> tuple[float, list]:
    r"""Worst per-step-normalized cumulative-log-value gap over a logarithmic
    (T, T') truncation grid past the burn-in.

    g(T, T') = | V(T)/T - V(T')/T' | ; returns the max over T'>T>=burn_in plus
    the per-horizon normalized value V(T)/T for the trajectory.
    """
    T = V.size
    hs = [h for h in log_steps(T, n=18) if h > burn_in]
    if len(hs) < 2:
        return float("nan"), []
    norm_vals = [(h, float(V[h - 1] / h)) for h in hs]
    worst = 0.0
    for i in range(len(norm_vals)):
        for j in range(i + 1, len(norm_vals)):
            worst = max(worst, abs(norm_vals[i][1] - norm_vals[j][1]))
    return worst, norm_vals


# --------------------------------------------------------------------------- #
# Pipeline.                                                                    #
# --------------------------------------------------------------------------- #


def run(cfg: RunConfig) -> dict:
    t0 = time.time()
    series = load_m4_hourly(cfg)
    n_used = len(series)

    # per-series per-eta horizon-stability gap; scale set per series from the
    # naive-forecast residual std (a data-driven Gaussian density scale)
    gaps = {f"{e:g}": [] for e in cfg.etas}
    regret_vs_best = {f"{e:g}": [] for e in cfg.etas}  # cumulative log-loss diff vs best expert
    bayes_coincidence_max_abs = 0.0
    weight_entropy = {f"{e:g}": [] for e in cfg.etas}
    # trajectory: per-eta normalized-value curve averaged across series (central view)
    traj_norm_vals: dict[str, dict] = {f"{e:g}": {} for e in cfg.etas}

    for s_idx, y in enumerate(series):
        # density scale: robust std of naive one-step residuals
        nr = np.diff(y)
        scale = float(np.std(nr)) if nr.size and np.std(nr) > 1e-6 else 1.0
        # best fixed expert cumulative log-value (for regret)
        F, _ = expert_forecasts(y)
        resid = (y[None, :] - F) / scale
        log_dens = -0.5 * resid ** 2 - 0.5 * np.log(2 * np.pi * scale ** 2)
        best_expert_V = np.max(np.cumsum(log_dens, axis=1)[:, -1])

        for e in cfg.etas:
            r = run_series(y, e, cfg.burn_in, scale)
            g, norm_vals = horizon_stability_gap(r["V"], cfg.burn_in)
            if not np.isnan(g):
                gaps[f"{e:g}"].append(g)
                # store the normalized-value curve for the trajectory (aligned by horizon)
                for h, nv in norm_vals:
                    traj_norm_vals[f"{e:g}"].setdefault(h, []).append(nv)
            regret_vs_best[f"{e:g}"].append(float(best_expert_V - r["V"][-1]))
            weight_entropy[f"{e:g}"].append(r["weight_entropy_final"])

        # Bayes-mixture coincidence at eta=1 (the first five series)
        if s_idx < 5:
            r1 = run_series(y, 1.0, cfg.burn_in, scale)
            vb = bayes_mixture_logvalue(y, scale)
            bayes_coincidence_max_abs = max(
                bayes_coincidence_max_abs, float(np.max(np.abs(r1["V"] - vb)))
            )

    # aggregate: per-eta mean gap + block-bootstrap CI over series
    per_eta = {}
    for e in cfg.etas:
        arr = np.array(gaps[f"{e:g}"])
        if arr.size >= 5:
            pt, lo, hi = block_bootstrap_mean(arr, block=20, n_boot=cfg.n_boot, seed=cfg.seed)
        else:
            pt, lo, hi = (float(np.mean(arr)) if arr.size else float("nan"), float("nan"), float("nan"))
        per_eta[f"{e:g}"] = {
            "eta": float(e),
            "mean_stability_gap": pt, "ci_lo": lo, "ci_hi": hi,
            "n_series": int(arr.size),
            "mean_regret_vs_best_expert": float(np.mean(regret_vs_best[f"{e:g}"])),
            "mean_weight_entropy": float(np.mean(weight_entropy[f"{e:g}"])),
        }

    # argmin-eta per series + bootstrap distribution
    eta_list = list(cfg.etas)
    per_series_gaps = np.array([[gaps[f"{e:g}"][k] if k < len(gaps[f"{e:g}"]) else np.nan
                                 for e in eta_list] for k in range(n_used)])
    valid = ~np.isnan(per_series_gaps).any(axis=1)
    psg = per_series_gaps[valid]
    argmin_counts = {f"{e:g}": 0 for e in eta_list}
    if psg.size:
        am = np.argmin(psg, axis=1)
        for a in am:
            argmin_counts[f"{eta_list[a]:g}"] += 1
    # bootstrap the modal argmin-eta
    rng = np.random.default_rng(cfg.seed)
    boot_argmin = []
    if psg.shape[0] >= 5:
        for _ in range(cfg.n_boot):
            idx = rng.integers(0, psg.shape[0], size=psg.shape[0])
            mean_gap = psg[idx].mean(axis=0)
            boot_argmin.append(eta_list[int(np.argmin(mean_gap))])
    boot_argmin_dist = {f"{e:g}": float(np.mean(np.array(boot_argmin) == e)) for e in eta_list} if boot_argmin else {}

    mean_gaps = {f"{e:g}": per_eta[f"{e:g}"]["mean_stability_gap"] for e in eta_list}
    argmin_eta_mean = min(mean_gaps, key=lambda k: mean_gaps[k]) if mean_gaps else None
    eta1_is_argmin = argmin_eta_mean == "1"
    # CI separation: is eta=1's CI below the neighbors' means?
    eta1 = per_eta.get("1", {})
    neighbors = [k for k in ("0.75", "1.5") if k in per_eta]
    eta1_ci_separated = bool(
        eta1 and all(eta1.get("ci_hi", np.inf) < per_eta[k]["mean_stability_gap"] for k in neighbors)
    ) if eta1_is_argmin else False

    # trajectory: mean normalized-value curve per eta over series-aligned horizons
    traj = {"per_eta": {}}
    for e in eta_list:
        d = traj_norm_vals[f"{e:g}"]
        hs = sorted(d.keys())
        traj["per_eta"][f"{e:g}"] = {
            "horizons": hs,
            "mean_norm_value": [float(np.mean(d[h])) for h in hs],
        }

    out = {
        "smoke": bool(cfg.smoke),
        "substitution_flag": False,
        "provenance": {
            "stream": "M4 Forecasting Competition (Hourly)",
            "url": "https://github.com/Mcompetitions/M4-methods",
            "n_series_used": n_used,
            "experts": expert_forecasts(series[0])[1] if series else [],
            "seasonality": SEASON,
        },
        "config": {
            "n_series": cfg.n_series, "etas": list(cfg.etas),
            "burn_in": cfg.burn_in, "n_boot": cfg.n_boot, "seed": cfg.seed,
        },
        "per_eta": per_eta,
        "argmin": {
            "mean_gap_argmin_eta": argmin_eta_mean,
            "eta1_is_argmin": bool(eta1_is_argmin),
            "eta1_ci_separated_from_neighbors": eta1_ci_separated,
            "per_series_argmin_counts": argmin_counts,
            "bootstrap_argmin_dist": boot_argmin_dist,
        },
        "bayes_mixture_coincidence_max_abs_logvalue_diff": bayes_coincidence_max_abs,
        "headline": {
            "eta1_minimizes_stability_gap": bool(eta1_is_argmin),
            "with_ci_separation": eta1_ci_separated,
            "argmin_eta": argmin_eta_mean,
            "interpretation": (
                "eta = 1 has the smallest mean horizon-stability gap on these series"
                if eta1_is_argmin else
                "eta = 1 does not have the smallest mean horizon-stability gap on these series; "
                f"the smallest is at eta = {argmin_eta_mean}"
            ),
        },
        "trajectory": traj,
        "wall_time_sec": round(time.time() - t0, 2),
    }
    return out


def main() -> None:
    global DATA
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=FOLDER / "data",
                    help="folder holding M4_Hourly-train.csv (default: data/)")
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the result is written; never results/")
    ap.add_argument("--smoke", action="store_true", help="a reduced configuration, for a quick check")
    args = ap.parse_args()
    DATA = args.data_dir
    cfg = RunConfig.smoke_cfg() if args.smoke else RunConfig()
    results = run(cfg)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{NAME}{'_smoke' if args.smoke else ''}.json"
    out.write_text(json.dumps(jsonable(results), indent=2) + "\n")
    h = results["headline"]
    p = results["provenance"]
    a = results["argmin"]
    print(f"done in {results['wall_time_sec']}s  (smoke={args.smoke})")
    print(f"  stream: {p['stream']}  n_series={p['n_series_used']}  experts={len(p['experts'])}")
    print(f"  Bayes-mixture coincidence at eta=1: max|V_hedge - V_bayes| = "
          f"{results['bayes_mixture_coincidence_max_abs_logvalue_diff']:.2e}")
    print("  per-eta mean horizon-stability gap:")
    for e in results["config"]["etas"]:
        pe = results["per_eta"][f"{e:g}"]
        print(f"    eta={e:>4g}: g={pe['mean_stability_gap']:.5g}  [{pe['ci_lo']:.4g}, {pe['ci_hi']:.4g}]  "
              f"regret={pe['mean_regret_vs_best_expert']:+.3g}")
    print(f"  argmin-eta (mean gap): {a['mean_gap_argmin_eta']}  | eta=1 is argmin: "
          f"{h['eta1_minimizes_stability_gap']}  | CI-sep: {h['with_ci_separation']}")
    print(f"  bootstrap argmin dist: {a['bootstrap_argmin_dist']}")
    print(f"  {h['interpretation']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
