r"""Where the regret-optimal learning rate of exponential weights sits, horizon by horizon.

Writes ``hedge_horizon_optimality.json``, the stored result of the same name in ``results/``.

On prediction with expert advice, the regret of the eta-mixture against the best fixed expert in
hindsight on the prefix of length T is

    R_eta(T) = max_a [cumulative log-value of expert a on the prefix of length T] - V_eta(T).

The script reads the map T |-> argmin_eta R_eta(T), its per-series version, and how often eta = 1
is the argmin, on the real streams and on a well-specified control (K fixed Gaussian experts, data
from one of them, so exponential weights at eta = 1 is exactly the Bayes posterior). It reports the
per-series distribution as well as the mean, because a mean over series can be carried by a
minority.

The horizon spread s_eta = max_T R_eta(T) - min_T R_eta(T) is reported but is not the criterion.
At eta = 1 the weights are exactly the Bayes posterior under a uniform prior, so R_1(T) lies in
[0, log K] for every T by the mix-loss bound: s_1 is small by theorem, not by measurement. The
confinement is measured here.

The data are the first 200 hourly series of the M4 Forecasting Competition (Makridakis, Spiliotis
and Assimakopoulos, 2020), ``data/M4_Hourly-train.csv`` (``data/fetch_data.py m4``), with the
10-forecaster panel, Gaussian density scale and burn-in of ``hedge_horizon_stability.py``.

Run from this folder's parent: ``python reproduce/hedge_horizon_optimality.py --out-dir <dir>``.
It needs numpy and pandas, and takes about half a minute.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

ETAS: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0)
BURN_IN = 48
N_SERIES = 200
SEASON = 24
N_BOOT = 2000
SEED = 42
FOLDER = Path(__file__).resolve().parents[1]
NAME = "hedge_horizon_optimality"
DATA = FOLDER / "data"  # main() sets it from --data-dir


def log_steps(T: int, n: int = 14) -> list[int]:
    xs = np.unique(np.round(np.exp(np.linspace(np.log(1.0), np.log(float(T)), n))).astype(int))
    return [int(x) for x in xs if 1 <= x <= T]


def expert_forecasts(y: np.ndarray) -> np.ndarray:
    """The panel: naive, seasonal-naive(24), drift, ma{3,6,12,24}, ses{.1,.3,.6}."""
    T = y.size
    preds: list[np.ndarray] = []
    naive = np.empty(T)
    naive[0] = y[0]
    naive[1:] = y[:-1]
    preds.append(naive)
    sn = np.empty(T)
    for t in range(T):
        sn[t] = y[t - SEASON] if t >= SEASON else y[max(0, t - 1)]
    preds.append(sn)
    drift = np.empty(T)
    drift[0] = y[0]
    for t in range(1, T):
        drift[t] = y[t - 1] + (y[t - 1] - y[0]) / max(t, 1)
    preds.append(drift)
    for w in (3, 6, 12, 24):
        ma = np.empty(T)
        csum = np.concatenate(([0.0], np.cumsum(y)))
        for t in range(T):
            lo = max(0, t - w)
            ma[t] = (csum[t] - csum[lo]) / max(t - lo, 1) if t > 0 else y[0]
        preds.append(ma)
    for al in (0.1, 0.3, 0.6):
        ses = np.empty(T)
        ses[0] = y[0]
        level = y[0]
        for t in range(1, T):
            ses[t] = level
            level = al * y[t] + (1 - al) * level
        preds.append(ses)
    return np.vstack(preds)


def hedge_value(log_dens: np.ndarray, eta: float) -> np.ndarray:
    """Cumulative mixture log-value of exponential weights at temperature eta."""
    N, T = log_dens.shape
    log_w = np.zeros(N)
    cum_S = np.zeros(N)
    V = np.zeros(T)
    cumV = 0.0
    for t in range(T):
        m = log_w.max()
        w = np.exp(log_w - m)
        w /= w.sum()
        terms = np.log(np.maximum(w, 1e-300)) + log_dens[:, t]
        mt = terms.max()
        cumV += mt + np.log(np.sum(np.exp(terms - mt)))
        V[t] = cumV
        cum_S += log_dens[:, t]
        log_w = eta * cum_S
    return V


def regret_panel(log_dens_list: list[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    """R[series, eta, horizon] on the common logarithmic grid past the burn-in."""
    Tmin = min(ld.shape[1] for ld in log_dens_list)
    grid = [h for h in log_steps(Tmin, n=14) if h > BURN_IN]
    R = np.zeros((len(log_dens_list), len(ETAS), len(grid)))
    for si, ld in enumerate(log_dens_list):
        best = np.max(np.cumsum(ld, axis=1), axis=0)
        for ei, e in enumerate(ETAS):
            V = hedge_value(ld, e)
            R[si, ei, :] = [best[h - 1] - V[h - 1] for h in grid]
    return R, grid


def analyse(R: np.ndarray, grid: list[int], n_experts: int) -> dict:
    rng = np.random.default_rng(SEED)
    n_series = R.shape[0]
    mean_R = R.mean(axis=0)                                   # [eta, horizon]
    per_horizon_argmin = [float(ETAS[int(np.argmin(mean_R[:, gi]))]) for gi in range(len(grid))]

    # per-series argmin at each horizon, and whether it moves
    ps_argmin = np.array([[int(np.argmin(R[si, :, gi])) for gi in range(len(grid))]
                          for si in range(n_series)])
    moves = [len(set(ps_argmin[si].tolist())) > 1 for si in range(n_series)]
    stable_idx = [si for si in range(n_series) if not moves[si]]
    stable_at: dict[str, int] = {}
    for si in stable_idx:
        k = f"{ETAS[ps_argmin[si, 0]]:g}"
        stable_at[k] = stable_at.get(k, 0) + 1

    # in how many series is eta = 1 the argmin at ANY horizon / at EVERY horizon
    i1 = ETAS.index(1.0)
    any_h = int(sum(1 for si in range(n_series) if (ps_argmin[si] == i1).any()))
    all_h = int(sum(1 for si in range(n_series) if (ps_argmin[si] == i1).all()))

    # the classical mix-loss confinement:  R_1(T) in [0, log K]
    logK = float(np.log(n_experts))
    # tolerance matters: the sequential loop accumulates float error against the
    # closed-form telescoping, so a bare > logK counts ~1e-12 excesses as violations
    tol = 1e-9
    over = {f"{e:g}": float(np.mean(R[:, ei, :] > logK + tol)) for ei, e in enumerate(ETAS)}
    max_excess = {f"{e:g}": float((R[:, ei, :] - logK).max()) for ei, e in enumerate(ETAS)}

    # the horizon spread, reported with BOTH summaries and explicitly not used as
    # the criterion (see the module docstring)
    S = R.max(axis=2) - R.min(axis=2)                          # [series, eta]
    boot = np.zeros((N_BOOT, len(ETAS)))
    for b in range(N_BOOT):
        boot[b, :] = S[rng.integers(0, n_series, n_series), :].mean(axis=0)
    spread = {
        f"{e:g}": {
            "mean": float(S[:, ei].mean()),
            "median": float(np.median(S[:, ei])),
            "ci_lo": float(np.percentile(boot[:, ei], 2.5)),
            "ci_hi": float(np.percentile(boot[:, ei], 97.5)),
            "argmin_series_count": int(np.sum(np.argmin(S, axis=1) == ei)),
        } for ei, e in enumerate(ETAS)
    }
    return {
        "n_series": n_series, "n_experts": n_experts, "log_K": logK,
        "horizons": grid,
        "mean_regret": {f"{e:g}": [float(v) for v in mean_R[ei, :]]
                        for ei, e in enumerate(ETAS)},
        "argmin_eta_per_horizon": per_horizon_argmin,
        "argmin_eta_distinct_values": sorted({v for v in per_horizon_argmin}),
        "series_whose_argmin_moves": int(sum(moves)),
        "series_with_stable_argmin": len(stable_idx),
        "stable_argmin_distribution": stable_at,
        "eta1_is_argmin_at_any_horizon_series": any_h,
        "eta1_is_argmin_at_every_horizon_series": all_h,
        "fraction_of_cells_above_logK": over,
        "max_excess_over_logK": max_excess,
        "logK_tolerance": tol,
        "horizon_spread_not_the_criterion": spread,
        "mean_R_at_eta1_by_horizon": [float(v) for v in mean_R[i1, :]],
    }


def load_real() -> list[np.ndarray]:
    import pandas as pd
    df = pd.read_csv(DATA / "M4_Hourly-train.csv")
    out = []
    for i in range(min(N_SERIES, df.shape[0])):
        v = df.iloc[i, 1:].to_numpy(dtype=np.float64)
        v = v[~np.isnan(v)]
        if v.size > BURN_IN + 64:
            nr = np.diff(v)
            scale = float(np.std(nr)) if nr.size and np.std(nr) > 1e-6 else 1.0
            F = expert_forecasts(v)
            resid = (v[None, :] - F) / scale
            out.append(-0.5 * resid ** 2 - 0.5 * np.log(2 * np.pi * scale ** 2))
    return out


def load_control(K: int = 10, T: int = 4000, n: int = 40) -> list[np.ndarray]:
    """Well-specified positive control: K fixed Gaussian experts, data from one of
    them, so exponential weights at eta = 1 is exactly the Bayes posterior."""
    rng = np.random.default_rng(7)
    mus = np.linspace(0.0, 4.5, K)
    out = []
    for _ in range(n):
        y = rng.normal(mus[0], 1.0, size=T)
        resid = (y[None, :] - mus[:, None]) / 1.0
        out.append(-0.5 * resid ** 2 - 0.5 * np.log(2 * np.pi))
    return out


def main() -> None:
    global DATA
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=FOLDER / "data",
                    help="folder holding M4_Hourly-train.csv (default: data/)")
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the result is written; never results/")
    args = ap.parse_args()
    DATA = args.data_dir
    t0 = time.time()
    real = load_real()
    Rr, gr = regret_panel(real)
    real_out = analyse(Rr, gr, real[0].shape[0])

    ctrl = load_control()
    Rc, gc = regret_panel(ctrl)
    ctrl_out = analyse(Rc, gc, 10)
    # the closed-form anchor: the Bayes mixture's regret reaches log K exactly
    i1 = ETAS.index(1.0)
    ctrl_out["anchor_abs_err_R1_vs_logK_at_max_horizon"] = float(
        abs(Rc[:, i1, -1].mean() - np.log(10)))

    res = {
        "substitution_flag": False,
        "smoke": False,
        "config": {"etas": list(ETAS), "burn_in": BURN_IN, "n_series": N_SERIES,
                   "seed": SEED, "n_boot": N_BOOT},
        "provenance": {"stream": "M4 Forecasting Competition (Hourly)",
                       "url": "https://github.com/Mcompetitions/M4-methods",
                       "n_series_used": real_out["n_series"],
                       "n_experts": real_out["n_experts"]},
        "real": real_out,
        "well_specified_control": ctrl_out,
        "wall_s": time.time() - t0,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{NAME}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"done in {res['wall_s']:.1f} s")
    print("\n--- REAL M4 Hourly ---")
    print(f"horizons                     {real_out['horizons']}")
    print(f"argmin_eta per horizon       {real_out['argmin_eta_per_horizon']}")
    print(f"distinct argmin values       {real_out['argmin_eta_distinct_values']}")
    print(f"series whose argmin moves    {real_out['series_whose_argmin_moves']} / {real_out['n_series']}")
    print(f"series with a stable argmin  {real_out['series_with_stable_argmin']}, at "
          f"{real_out['stable_argmin_distribution']}")
    print(f"eta=1 argmin at any horizon  {real_out['eta1_is_argmin_at_any_horizon_series']} series")
    print(f"eta=1 argmin at all horizons {real_out['eta1_is_argmin_at_every_horizon_series']} series")
    print(f"log K                        {real_out['log_K']:.17g}")
    print(f"fraction of cells above logK {real_out['fraction_of_cells_above_logK']}")
    print("mean R at eta=1 by horizon   "
          + ", ".join(f"{v:.6g}" for v in real_out['mean_R_at_eta1_by_horizon']))
    for e in ("0.1", "1", "5"):
        s = real_out["horizon_spread_not_the_criterion"][e]
        print(f"  spread eta={e:>4}: mean {s['mean']:.6g}  median {s['median']:.6g}  "
              f"argmin-series {s['argmin_series_count']}")
    print("\n--- WELL-SPECIFIED CONTROL ---")
    print(f"argmin_eta per horizon       {ctrl_out['argmin_eta_per_horizon']}")
    print(f"|mean R_1(T_max) - log K|    "
          f"{ctrl_out['anchor_abs_err_R1_vs_logK_at_max_horizon']:.17g}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
