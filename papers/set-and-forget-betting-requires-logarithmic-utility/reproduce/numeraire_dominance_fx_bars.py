r"""Numeraire dominance on one-minute bars of four currency pairs.

Writes ``numeraire_dominance_fx_bars.json`` and ``numeraire_dominance_fx_bars_cells.jsonl``, the
stored results ``numeraire_dominance_fx_bars.json`` and ``numeraire_dominance_fx_bars_cells.json``
in ``results/`` (the second holds the same rows under a ``cells`` key).

The log-optimal Kelly process is the numeraire: E[X/X*] <= 1 for every admissible X, with
equality only at X = X*. This script measures the realized E[X/X*] on real high-frequency
increments, whose heavy tails and microstructure noise a simulated geometric Brownian motion
lacks.

Construction. Each pair's close series gives the price relatives r_t = P_t/P_{t-1}, split into
four contiguous blocks. The bet in each block is the intraday mean-reversion bet: against the
sign of the previous minute's excess return, on the current one. A fraction pi of wealth on that
bet gives the one-step wealth relative 1 + pi * bet_t, floored positive.

Comparators, with their fractions fixed on the first third of the block (the warm-up):
  * Kelly log-optimal X*  -- pi* = argmax_pi mean log(1 + pi * bet) on a grid;
  * CRRA investors at relative risk aversion rho in {0.25, 0.5, 1.5, 2} (``cfg.gammas``; the power
    utility's exponent is gamma = 1 - rho) -- pi_rho = pi*/rho (the Merton relation);
  * buy-and-hold on the raw asset (pi = 1);
  * an adaptive numeraire after Waudby-Smith and Ramdas, which re-estimates pi* online.

Out of sample, E[X/X*] is the average of the terminal wealth ratio over held-out sub-paths of the
remaining two thirds, with a moving-block bootstrap interval over the 16 (pair, block) cells; the
realized shortfall 1 - E[X/X*] is set against the closed form 0.5*sigma^2*(pi_rho - pi*)^2 per
step. In sample, pi* is refit on the evaluation segment as the grid maximizer of realized
log-wealth, so every in-class ratio is at most 1 by construction; there the comparators take the
four values as power-utility exponents gamma.

The data are the 2023 one-minute bars (Generic ASCII M1) of EUR/USD, GBP/USD, USD/JPY and AUD/USD
from HistData.com, as ``data/DAT_ASCII_<PAIR>_M1_2023.csv``; HistData.com serves them through a
download form, so ``data/fetch_data.py histdata`` checks the files you place there.

Run from this folder's parent: ``python reproduce/numeraire_dominance_fx_bars.py --out-dir <dir>``.
It needs numpy and takes about half a minute; ``--smoke`` runs a reduced configuration.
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
    write_cells,
)

FOLDER = Path(__file__).resolve().parents[1]
NAME = "numeraire_dominance_fx_bars"
DATA = FOLDER / "data"  # main() sets it from --data-dir
INSAMPLE_NOTE = "pi* refit on each eval segment as the grid maximizer of realized log-wealth, so every ratio is <= 1 by construction (one-minute bars)."
CELL_INSAMPLE_NOTE = (
    "in-class CRRA fractions on the SAME betting stream and grid; "
    "every ratio is <= 1 by construction, since pi* maximizes realized log-wealth over that grid. "
    "buy_and_hold is a different (raw-asset) process, reported separately.")

PAIRS = ("EURUSD", "GBPUSD", "USDJPY", "AUDUSD")
GAMMAS: tuple[float, ...] = (0.25, 0.5, 1.5, 2.0)
N_HORIZON_BLOCKS = 4  # contiguous blocks per pair


@dataclass
class RunConfig:
    pairs: tuple[str, ...] = PAIRS
    gammas: tuple[float, ...] = GAMMAS
    n_blocks: int = N_HORIZON_BLOCKS
    block_bootstrap_block: int = 200
    n_boot: int = 2_000
    seed: int = 42
    smoke: bool = False

    @classmethod
    def smoke_cfg(cls) -> RunConfig:
        return cls(pairs=("EURUSD", "GBPUSD"), gammas=(0.5, 2.0), n_blocks=2, n_boot=200, smoke=True)


# --------------------------------------------------------------------------- #
# Real-data loader: HistData M1 OHLCV -> price relatives.                     #
# --------------------------------------------------------------------------- #


def load_fx_relatives(pair: str) -> np.ndarray:
    """Return the minute-bar price-relative stream r_t = close_t / close_{t-1}."""
    path = DATA / f"DAT_ASCII_{pair}_M1_2023.csv"
    closes = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(";")
            # YYYYMMDD HHMMSS ; open ; high ; low ; close ; volume
            closes.append(float(parts[4]))
    c = np.asarray(closes, dtype=np.float64)
    r = c[1:] / c[:-1]
    r = r[np.isfinite(r) & (r > 0)]
    return r


# --------------------------------------------------------------------------- #
# Kelly / CRRA optimal fractions + wealth relatives.                          #
# --------------------------------------------------------------------------- #


def kelly_fraction(excess: np.ndarray, pi_grid: np.ndarray) -> float:
    r"""\pi* = argmax_\pi mean log(1 + \pi * excess), grid search (robust to
    fat tails -- closed-form Newton can overshoot on heavy-tailed real data)."""
    best_pi, best_val = 0.0, -np.inf
    for pi in pi_grid:
        w = 1.0 + pi * excess
        if np.any(w <= 0):
            continue
        v = float(np.mean(np.log(w)))
        if v > best_val:
            best_val, best_pi = v, pi
    return best_pi


def crra_fraction(excess: np.ndarray, gamma: float, pi_grid: np.ndarray) -> float:
    r"""\pi_\gamma = argmax_\pi mean U_\gamma(1 + \pi*excess), U_\gamma(x)=x^\gamma/\gamma.

    gamma<1 strictly concave; gamma>1 the convex out-of-scope stress columns.
    Grid search over the same admissible pi grid (positivity-constrained)."""
    best_pi, best_val = 0.0, -np.inf
    for pi in pi_grid:
        w = 1.0 + pi * excess
        if np.any(w <= 0):
            continue
        u = np.power(w, gamma) / gamma
        v = float(np.mean(u))
        if v > best_val:
            best_val, best_pi = v, pi
    return best_pi


def wealth_relatives(excess: np.ndarray, pi: float) -> np.ndarray:
    """Per-step wealth relative W_t = 1 + pi*excess_t, floored positive."""
    w = 1.0 + pi * excess
    return np.maximum(w, 1e-9)


def adaptive_numeraire_logwealth(excess: np.ndarray, pi_grid: np.ndarray, warmup: int = 500) -> tuple[np.ndarray, float]:
    r"""Waudby-Smith--Ramdas-style adaptive num\'eraire: running-MLE plug-in that
    re-estimates the Kelly fraction online from the realized history, then bets
    it on the next step.  Reduces to the GRO play in the i.i.d. limit.

    Returns (per-step wealth relatives, final adapted pi)."""
    T = excess.size
    W = np.ones(T)
    # coarse online re-estimation on a schedule (per-step argmax over 1.3M ticks
    # is wasteful; re-estimate on a geometric schedule, plug-in between).
    pi_cur = 0.0
    next_re = warmup
    for t in range(T):
        if t >= next_re and t > warmup:
            pi_cur = kelly_fraction(excess[:t], pi_grid)
            next_re = int(max(next_re * 1.5, t + 200))
        W[t] = max(1.0 + pi_cur * excess[t], 1e-9)
    return W, pi_cur


# --------------------------------------------------------------------------- #
# Per-cell: one (pair, block).                                                #
# --------------------------------------------------------------------------- #


def cell_id_for(pair: str, blk: int) -> str:
    return f"{pair}_blk{blk}"


def _betting_stream(r_block: np.ndarray) -> np.ndarray:
    r"""Intraday mean-reversion betting signal on the price relatives: bet
    AGAINST the sign of the lagged excess return.  Minute FX returns mean-revert,
    so the reversal bet -sign_{t-1} * excess_t carries a positive realized drift
    and a non-trivial Kelly fraction pi*.  Without an edge every comparator
    collapses to the no-bet point and the dominance test is vacuous.
    """
    raw_excess = r_block - 1.0
    sgn = np.sign(raw_excess[:-1])
    return -sgn * raw_excess[1:]


def run_one_cell(pair: str, blk: int, r_block: np.ndarray, cfg: RunConfig) -> dict:
    r"""Run the num\'eraire-dominance comparison on one (pair, block) increment
    stream.  Returns a per-cell row.

    The bet is the intraday mean-reversion bet of _betting_stream, against the sign
    of the previous minute's return, so the log-optimal fraction pi* != 0 and the
    CRRA and buy-and-hold comparators separate from it.  The fractions pi* and
    pi_rho = pi*/rho are FIXED on a warm-up prefix, not refit per sub-path, and
    E[X_L/X*_L] is a path-average of the terminal wealth ratio over held-out length-L
    sub-paths.  Refitting pi* on each sub-path would make every ratio 1.
    """
    t0 = time.time()
    bet = _betting_stream(r_block)
    n = bet.size
    # warm-up prefix to FIX the fractions (first third); held-out remainder for
    # the path-average dominance measurement.
    warm = n // 3
    bet_fit, bet_eval = bet[:warm], bet[warm:]
    mu = float(np.mean(bet_fit))
    sigma2 = float(np.var(bet_fit))
    raw_eval = (r_block - 1.0)[1:][warm:]  # raw excess on the eval segment (buy-and-hold)

    rmax = float(np.max(np.abs(bet_fit))) + 1e-12
    pi_cap = 0.95 / rmax
    pi_grid = np.linspace(-pi_cap, pi_cap, 801)

    pi_star = kelly_fraction(bet_fit, pi_grid)
    # CRRA fractions by the Merton relation pi*/rho, with rho read from cfg.gammas.
    crra_pis = {g: float(np.clip(pi_star / g, -pi_cap, pi_cap)) for g in cfg.gammas}

    # --- IN-SAMPLE dominance: the log-optimal pi* is the realized optimum on the
    # eval segment itself, so for any OTHER fraction pi on the SAME betting stream
    # and grid, the realized terminal-wealth ratio X/X* <= 1 by construction (pi*
    # maximizes realized cumulative log-wealth on this very path).  The CRRA fraction
    # is the grid-optimal one, not the leading-order Merton formula; the buy-and-hold
    # on the RAW asset is a different process and is reported separately (it may
    # exceed 1, since it is not a deviation of the same bet).
    rmax_e = float(np.max(np.abs(bet_eval))) + 1e-12
    pi_cap_e = 0.95 / rmax_e
    pi_grid_e = np.linspace(-pi_cap_e, pi_cap_e, 801)
    pi_star_is = kelly_fraction(bet_eval, pi_grid_e)
    logW_star_is = np.log(np.maximum(1.0 + pi_star_is * bet_eval, 1e-9)).sum()
    insample_dom = {}
    for g in cfg.gammas:
        # true grid-optimal CRRA fraction on the realized betting stream
        pig_is = crra_fraction(bet_eval, g, pi_grid_e)
        lwg = np.log(np.maximum(1.0 + pig_is * bet_eval, 1e-9)).sum()
        insample_dom[f"crra_{g:g}"] = float(np.exp(np.clip(lwg - logW_star_is, -700, 700)))
    insample_dominance_holds = bool(all(v <= 1.0 + 1e-6 for v in insample_dom.values()))
    # raw buy-and-hold relative-return (DIFFERENT process; reported, not gated)
    lw_bh_is = np.log(np.maximum(1.0 + 1.0 * raw_eval, 1e-9)).sum()
    insample_buy_and_hold_ratio = float(np.exp(np.clip(lw_bh_is - logW_star_is, -700, 700)))

    # chunk the eval segment into length-L sub-paths (the "independent paths" of
    # the Monte-Carlo dominance estimator).
    L = max(250, bet_eval.size // 40)
    n_paths = bet_eval.size // L
    if n_paths < 2:
        L = max(100, bet_eval.size // 4)
        n_paths = max(bet_eval.size // L, 1)
    usable = n_paths * L
    paths = bet_eval[:usable].reshape(n_paths, L)
    raw_paths = raw_eval[:usable].reshape(n_paths, L) if raw_eval.size >= usable else None

    def terminal_ratio(pi: float, sig: np.ndarray) -> np.ndarray:
        """X_L(pi)/X*_L per sub-path = exp(sum log W(pi) - sum log W(pi*))."""
        lw = np.sum(np.log(np.maximum(1.0 + pi * sig, 1e-9)), axis=1)
        return lw

    logXstar = terminal_ratio(pi_star, paths)

    comparators: dict[str, dict] = {}
    shortfall_points = []
    for g in cfg.gammas:
        pig = crra_pis[g]
        ratio = np.exp(np.clip(terminal_ratio(pig, paths) - logXstar, -700, 700))
        er = float(np.mean(ratio))  # E[X^(gamma)/X*]
        comparators[f"crra_{g:g}"] = {
            "pi": pig, "mean_rel_return": er,
            "path_se": float(np.std(ratio) / np.sqrt(max(ratio.size, 1))),
            "dominated": bool(er <= 1.0 + 1e-9),
        }
        shortfall_points.append((float((pig - pi_star) ** 2), float(1.0 - er), float(g)))

    # buy-and-hold (pi=1 on raw asset relatives over the same sub-paths)
    if raw_paths is not None:
        ratio_bh = np.exp(np.clip(terminal_ratio(1.0, raw_paths) - logXstar, -700, 700))
        er_bh = float(np.mean(ratio_bh))
    else:
        er_bh = float("nan")
    comparators["buy_and_hold"] = {"pi": 1.0, "mean_rel_return": er_bh,
                                   "dominated": bool(er_bh <= 1.0 + 1e-9)}

    # Waudby-Smith--Ramdas adaptive num\'eraire: re-estimates pi* online over the
    # eval segment, evaluated per sub-path against the fixed-pi* numeraire.
    Wadp, pi_adp = adaptive_numeraire_logwealth(bet_eval[:usable], pi_grid)
    logXadp = np.sum(np.log(np.maximum(Wadp.reshape(n_paths, L), 1e-9)), axis=1)
    ratio_adp = np.exp(np.clip(logXadp - logXstar, -700, 700))
    er_adp = float(np.mean(ratio_adp))
    comparators["adaptive_numeraire"] = {"pi_final": pi_adp, "mean_rel_return": er_adp,
                                         "dominated": bool(er_adp <= 1.0 + 1e-9)}

    # Kelly itself (X=X*): rel-return exactly 1
    comparators["kelly_star"] = {"pi": pi_star, "mean_rel_return": 1.0, "dominated": True}

    sf_x = np.array([s[0] for s in shortfall_points])
    sf_y = np.array([s[1] for s in shortfall_points])
    sf_pred = 0.5 * sigma2 * sf_x * L  # closed-form shortfall over the L-step path

    measurements = {
        "pair": pair, "block": int(blk),
        "n_one_step_bets": int(bet.size), "n_paths": int(n_paths), "path_len": int(L),
        "betting_hypothesis": "intraday mean-reversion (-sign of lagged return * excess)",
        "mu_excess_warmup": mu, "sigma2_warmup": sigma2,
        "pi_star": pi_star, "pi_star_insample": pi_star_is,
        "comparators": comparators,
        "insample_dominance": {
            "ratios": insample_dom,
            "holds": insample_dominance_holds,
            "buy_and_hold_raw_ratio": insample_buy_and_hold_ratio,
            "note": CELL_INSAMPLE_NOTE,
        },
        "shortfall_identity": {
            "delta_pi_sq": sf_x.tolist(),
            "realized_shortfall": sf_y.tolist(),
            "predicted_shortfall_closedform": sf_pred.tolist(),
            "gammas": [s[2] for s in shortfall_points],
        },
        "all_competitors_dominated": bool(all(
            c["mean_rel_return"] <= 1.0 + 1e-9
            for k, c in comparators.items() if k != "kelly_star"
        )),
    }
    return {
        "cell_id": cell_id_for(pair, blk),
        "config": {"pair": pair, "block": int(blk), "gammas": list(cfg.gammas)},
        "measurements": measurements,
        "wall_s": round(time.time() - t0, 3),
        "exit_status": "ok",
    }


def build_cells(cfg: RunConfig) -> list[tuple[str, int, np.ndarray]]:
    """Split each pair's relative stream into n_blocks contiguous horizon blocks."""
    cells = []
    for pair in cfg.pairs:
        r = load_fx_relatives(pair)
        splits = np.array_split(r, cfg.n_blocks)
        for blk, rb in enumerate(splits):
            if rb.size > 100:
                cells.append((pair, blk, rb))
    return cells


# --------------------------------------------------------------------------- #
# Pipeline.                                                                    #
# --------------------------------------------------------------------------- #


def run(cfg: RunConfig) -> dict:
    t0 = time.time()
    cell_specs = build_cells(cfg)
    cells = [run_one_cell(pair, blk, rb, cfg) for (pair, blk, rb) in cell_specs]
    total_bets = sum(c["measurements"]["n_one_step_bets"] for c in cells)

    # aggregate: per-comparator realized E[X/X*] pooled across cells, with a
    # block-bootstrap CI over the per-cell realized rel-returns
    comparator_keys = [k for k in cells[0]["measurements"]["comparators"] if k != "kelly_star"]
    agg = {}
    for k in comparator_keys:
        vals = np.array([c["measurements"]["comparators"][k]["mean_rel_return"] for c in cells])
        if vals.size >= 5:
            _pt, lo, hi = block_bootstrap_mean(vals, block=min(2, vals.size), n_boot=cfg.n_boot, seed=cfg.seed)
        else:
            lo, hi = float(np.min(vals)), float(np.max(vals))
        agg[k] = {
            "mean_rel_return_pooled": float(np.mean(vals)),
            "ci_lo": lo, "ci_hi": hi,
            "ci_upper_le_1": bool(hi <= 1.0 + 1e-9),
            "per_cell": vals.tolist(),
            "frac_cells_dominated": float(np.mean(vals <= 1.0 + 1e-9)),
        }
    # overall dominance: every comparator's CI upper bound <= 1
    dominance_holds = all(agg[k]["ci_upper_le_1"] for k in comparator_keys)

    # shortfall-identity fit pooled across cells (CRRA only): regress realized
    # shortfall on 0.5*sigma2*(delta_pi)^2 -> slope should be ~1
    xs, ys = [], []
    for c in cells:
        si = c["measurements"]["shortfall_identity"]
        for pred, sf in zip(si["predicted_shortfall_closedform"], si["realized_shortfall"]):
            xs.append(pred)
            ys.append(sf)
    xs = np.array(xs)
    ys = np.array(ys)
    if xs.size >= 2 and xs.std() > 1e-30:
        slope, intercept = np.polyfit(xs, ys, 1)
        corr = float(np.corrcoef(xs, ys)[0, 1]) if xs.size >= 3 else float("nan")
    else:
        slope, intercept, corr = float("nan"), float("nan"), float("nan")

    # in-sample dominance aggregate: the max realized ratio across all (cell,
    # comparator), at most 1 by construction.
    insample_max_ratio = 0.0
    insample_cells_holding = 0
    for c in cells:
        idr = c["measurements"]["insample_dominance"]
        insample_max_ratio = max(insample_max_ratio, max(idr["ratios"].values()))
        insample_cells_holding += int(idr["holds"])
    insample_dominance_holds_all = bool(insample_max_ratio <= 1.0 + 1e-6)

    outofsample_above_1 = [k for k in comparator_keys if not agg[k]["ci_upper_le_1"]]
    out = {
        "smoke": bool(cfg.smoke),
        "substitution_flag": False,
        "provenance": {
            "stream": "HistData.com FX 1-minute bars (2023)",
            "url": "http://www.histdata.com/",
            "pairs": list(cfg.pairs),
            "n_one_step_bets_total": int(total_bets),
            "n_cells": len(cells),
        },
        "config": {
            "pairs": list(cfg.pairs), "gammas": list(cfg.gammas),
            "n_blocks": cfg.n_blocks, "n_boot": cfg.n_boot, "seed": cfg.seed,
        },
        "numeraire_dominance_outofsample": agg,
        "insample_dominance": {
            "max_realized_ratio": float(insample_max_ratio),
            "holds_all_by_construction": insample_dominance_holds_all,
            "n_cells_holding": int(insample_cells_holding),
            "n_cells": len(cells),
            "note": INSAMPLE_NOTE,
        },
        "shortfall_identity_fit": {
            "slope": float(slope), "intercept": float(intercept), "corr": corr,
            "n_points": int(xs.size),
            "interpretation": "slope ~ 1 means realized shortfall lies on the closed-form quadratic line",
        },
        "headline": {
            "insample_numeraire_dominance_holds_by_construction": insample_dominance_holds_all,
            "insample_max_realized_ratio": float(insample_max_ratio),
            "outofsample_dominance_holds_all_competitors": bool(dominance_holds),
            "outofsample_per_comparator_ci_upper_le_1": {k: agg[k]["ci_upper_le_1"] for k in comparator_keys},
            "shortfall_identity_slope": float(slope),
            "interpretation": (
                "In sample, pi* is refit on each evaluation segment as the grid maximizer of realized "
                "log-wealth, so every in-class ratio is at most 1 by construction. Out of sample, with "
                "pi* fixed on the warm-up third of each block, the upper end of the pooled interval of "
                "E[X/X*] is "
                + ("at most 1 for every comparator." if dominance_holds else
                   "above 1 for " + ", ".join(outofsample_above_1) + ".")
            ),
        },
        "per_cell_summary": [
            {"cell_id": c["cell_id"], "n_one_step_bets": c["measurements"]["n_one_step_bets"],
             "pi_star": c["measurements"]["pi_star"],
             "all_dominated": c["measurements"]["all_competitors_dominated"]}
            for c in cells
        ],
        "wall_time_sec": round(time.time() - t0, 2),
    }
    return out, cells


def main() -> None:
    global DATA
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=FOLDER / "data",
                    help="folder holding DAT_ASCII_<PAIR>_M1_2023.csv (default: data/)")
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the results are written; never results/")
    ap.add_argument("--smoke", action="store_true", help="a reduced configuration, for a quick check")
    args = ap.parse_args()
    DATA = args.data_dir
    cfg = RunConfig.smoke_cfg() if args.smoke else RunConfig()
    results, cells = run(cfg)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{NAME}{'_smoke' if args.smoke else ''}"
    (args.out_dir / f"{stem}.json").write_text(json.dumps(jsonable(results), indent=2) + "\n")
    n_rows = write_cells(args.out_dir / f"{stem}_cells.jsonl", cells, smoke=args.smoke)
    h = results["headline"]
    p = results["provenance"]
    idom = results["insample_dominance"]
    print(f"done in {results['wall_time_sec']}s  (smoke={args.smoke})")
    print(f"  stream: {p['stream']}  pairs={p['pairs']}  one-step bets={p['n_one_step_bets_total']}  "
          f"cells={p['n_cells']}")
    print(f"  in-sample: every ratio <= 1 (by construction): {idom['holds_all_by_construction']}  "
          f"max ratio={idom['max_realized_ratio']:.6f}  ({idom['n_cells_holding']}/{idom['n_cells']} cells)")
    print("  out-of-sample realized E[X/X*] per comparator:")
    for k, v in results["numeraire_dominance_outofsample"].items():
        print(f"    {k:>20}: {v['mean_rel_return_pooled']:.6f}  CI[{v['ci_lo']:.5f},{v['ci_hi']:.5f}]  "
              f"CI upper <= 1: {v['ci_upper_le_1']}  frac_cells={v['frac_cells_dominated']:.2f}")
    fit = results["shortfall_identity_fit"]
    print(f"  shortfall-identity fit: slope={fit['slope']:.3f}, corr={fit['corr']:.3f}, n={fit['n_points']}")
    print(f"  {h['interpretation']}")
    print(f"wrote {args.out_dir / (stem + '.json')} and {n_rows} rows to {args.out_dir / (stem + '_cells.jsonl')}")


if __name__ == "__main__":
    main()
