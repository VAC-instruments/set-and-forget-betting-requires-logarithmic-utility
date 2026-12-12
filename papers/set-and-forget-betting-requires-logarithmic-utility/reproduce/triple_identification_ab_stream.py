r"""Triple identification on a real A/B stream: the Criteo Uplift Prediction Dataset.

Writes ``triple_identification_ab_stream.json``, the stored result of the same name in
``results/``.

The stream is the conversion label of the treatment arm of a 300,000-row subsample of the Criteo
Uplift Prediction Dataset, version 2.1 (Diemert, Betlei, Renaudin and Amini, 2018): every 40th row
of the first 12 million rows of the file, read in file order. ``data/fetch_data.py criteo`` writes
it to ``data/criteo_uplift_subset.csv``. The null is a Bernoulli base rate ``p0`` at five
multiples of the control arm's conversion rate.

The log-optimal e-process bets the running Laplace-smoothed conversion rate,

   E*_t = (phat_{t-1}/p0)^{x_t} ((1-phat_{t-1})/(1-p0))^{1-x_t}.

For the CRRA utility ``U_gamma`` the one-step factor is tilted to

   E_gamma propto (E*)^{1/(1-gamma)},

renormalized to mean one under the null ``Ber(p0)``. For ``gamma < 1`` this is the
``U_gamma``-optimal one-step e-variable against the plug-in alternative; at the convex
``gamma = 1.5`` the same first-order condition gives a stationary point, which minimizes expected
utility. The script measures the three role gaps

  Delta_a := E_P[log E*] - E_P[log E_U]              (growth gap, nats per step)
  Delta_b := max(0, E_P[E*/E_U] - 1)                 (numeraire excess)
  Delta_c := E_P[log(E*/E_U)]                        (log-dominance gap)

as per-step averages over the stream, at each null base rate, with BCa intervals over the five
rates; under ``U = log`` the three gaps are zero by definition and are entered as zeros. It also
records, at each base rate, whether each e-process crosses Ville's threshold ``log(1/alpha)``,
``alpha = 0.05``, and the gaps along a logarithmic grid of horizons at the central base rate.
All accumulation is in the log domain.

Run from this folder's parent: ``python reproduce/triple_identification_ab_stream.py --out-dir
<dir>``. It needs numpy and takes a few seconds; ``--smoke`` runs a reduced configuration.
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
    bca_bootstrap_mean,
    jsonable,
    log_steps,
    ville_first_crossing,
)

FOLDER = Path(__file__).resolve().parents[1]
NAME = "triple_identification_ab_stream"
STREAM = "Criteo Uplift Prediction Dataset v2.1 (subset: every 40th row of the first 12M rows)"

# The strictly concave comparators gamma < 1, and one convex stress case.
GAMMAS: tuple[float, ...] = (0.25, 0.5, 1.5)
ALPHA = 0.05


@dataclass
class RunConfig:
    n_events: int = 200_000  # treatment-arm events used
    gammas: tuple[float, ...] = GAMMAS
    # composite-null base-rate grid: a small spread around the realized control rate
    p0_grid_rel: tuple[float, ...] = (0.6, 0.8, 1.0, 1.25, 1.6)
    laplace: float = 1.0
    n_boot: int = 2_000
    seed: int = 42
    smoke: bool = False

    @classmethod
    def smoke_cfg(cls) -> RunConfig:
        return cls(n_events=4_000, gammas=(0.5,), p0_grid_rel=(0.8, 1.0, 1.25), n_boot=200, smoke=True)


# --------------------------------------------------------------------------- #
# Real-data loader.                                                           #
# --------------------------------------------------------------------------- #


def load_criteo(cfg: RunConfig, data_dir: Path) -> dict:
    """Return the realized treatment-arm conversion stream + control-arm rate.

    The Criteo subset csv carries (treatment, conversion, visit) per event.
    The composite null is "treatment conversion rate = control base-rate" --
    so the alternative-bearing data is the treatment arm, and the null
    base-rate is anchored to the realized control conversion rate.
    """
    import csv

    path = data_dir / "criteo_uplift_subset.csv"
    trt, ctrl = [], []
    with path.open() as f:
        rd = csv.DictReader(f)
        for row in rd:
            c = int(row["conversion"])
            if row["treatment"] == "1":
                trt.append(c)
            else:
                ctrl.append(c)
    trt = np.array(trt, dtype=np.float64)
    ctrl = np.array(ctrl, dtype=np.float64)
    # the rows are in FILE order, not arrival order (the first 139,294 rows of the
    # stride subset are all treatment, and the conversion rate drifts along the file);
    # the stream is the first n_events treatment rows in that order
    x = trt[: cfg.n_events]
    ctrl_rate = float(ctrl.mean()) if ctrl.size else float("nan")
    trt_rate = float(trt.mean()) if trt.size else float("nan")
    return {
        "x": x,
        "n_trt_total": int(trt.size),
        "n_ctrl_total": int(ctrl.size),
        "ctrl_rate": ctrl_rate,
        "trt_rate": trt_rate,
        "source": STREAM,
        "url": "https://huggingface.co/datasets/criteo/criteo-uplift",
    }


# --------------------------------------------------------------------------- #
# Log-optimal (Kelly) e-process and the closed-form U_gamma tilt.             #
# --------------------------------------------------------------------------- #


def gro_logE_increments(x: np.ndarray, p0: float, laplace: float) -> np.ndarray:
    r"""Per-step log E*_t of the plug-in Kelly e-process against the null base rate p0."""
    eps = 1e-12
    T = x.size
    cum_prev = np.concatenate(([0.0], np.cumsum(x[:-1])))
    ts = np.arange(T)
    phat = (cum_prev + laplace) / (ts + 2.0 * laplace)
    phat = np.clip(phat, eps, 1.0 - eps)
    p0c = float(np.clip(p0, eps, 1.0 - eps))
    inc = x * np.log(phat / p0c) + (1.0 - x) * np.log((1.0 - phat) / (1.0 - p0c))
    return inc  # length T, per-step log-LR increment of E*


def role_gaps_for_gamma(
    logE_star_inc: np.ndarray,
    x: np.ndarray,
    p0: float,
    gamma: float | None,
    laplace: float,
) -> dict:
    r"""Compute (Delta_a, Delta_b, Delta_c) for utility U at this p0 cell.

    E_U propto (E*)^{1/(1-gamma)}, renormalized E_Q[E_U]=1 under Q=Ber(p0);
    gamma=None selects U=log (E_U == E*, all gaps identically 0).

    The U_gamma-optimal e-variable solves max_E E_P[U_gamma(E)] subject to E_Q[E] = 1 (P the
    alternative, Q the null). Its first-order condition p U'(E) = lambda q gives
    E = (lambda q/p)^{1/(gamma-1)} = lambda' (p/q)^{1/(1-gamma)}, so the exponent on
    E* = p/q is 1/(1-gamma), which equals 1 at gamma = 0.

    All in the log domain.  The per-step normalizer of the power-tilted
    e-variable is computed analytically under the Bernoulli null:
       E_Q[(g_t)^beta]  where g_t is the GRO single-step e-value
       g_t(1) = phat/p0  (prob p0 under Q), g_t(0) = (1-phat)/(1-p0)  (prob 1-p0)
    so log Z_t = logsumexp( log p0 + beta*log(phat/p0),
                            log(1-p0) + beta*log((1-phat)/(1-p0)) ).
    The tilted per-step log-increment is beta*logE_star_inc - logZ_t, and the
    cumulative log E_U trace is its cumsum.  Role-gaps are sample averages
    over the realized stream (estimating E_P[.]).
    """
    T = x.size
    cum_logE_star = np.cumsum(logE_star_inc)
    if gamma is None:
        # log: E_U == E*; all three gaps exactly 0 (structural).
        return {
            "gamma": None,
            "delta_a": 0.0, "delta_b": 0.0, "delta_c": 0.0,
            "cum_logE_U_final": float(cum_logE_star[-1]),
            "cum_logE_star_final": float(cum_logE_star[-1]),
            "logE_star_inc": logE_star_inc, "logE_U_inc": logE_star_inc.copy(),
        }
    beta = 1.0 / (1.0 - gamma)
    eps = 1e-12
    p0c = float(np.clip(p0, eps, 1.0 - eps))
    # recover phat from logE_star_inc is awkward; recompute directly.
    cum_prev = np.concatenate(([0.0], np.cumsum(x[:-1])))
    ts = np.arange(T)
    phat = np.clip((cum_prev + laplace) / (ts + 2.0 * laplace), eps, 1.0 - eps)
    # single-step log e-values for the two Bernoulli outcomes
    log_g1 = np.log(phat / p0c)            # outcome x=1
    log_g0 = np.log((1.0 - phat) / (1.0 - p0c))  # outcome x=0
    # per-step normalizer logZ_t = logsumexp over outcomes weighted by Q
    a = np.log(p0c) + beta * log_g1
    b = np.log(1.0 - p0c) + beta * log_g0
    m = np.maximum(a, b)
    logZ = m + np.log(np.exp(a - m) + np.exp(b - m))
    # tilted per-step log-increment of E_U on the REALIZED outcomes
    logE_U_inc = beta * logE_star_inc - logZ
    cum_logE_U = np.cumsum(logE_U_inc)
    # role-gaps as sample averages (estimating E_P[.]) at the realized horizon
    # Delta_a = E_P[log E*] - E_P[log E_U]; we use the per-step expectations
    # averaged, i.e. the mean per-step log-value, scaled to the cumulative
    # difference at T (both are linear in the increments).
    delta_a = float(np.mean(logE_star_inc) - np.mean(logE_U_inc))
    # Delta_b = max(0, E_P[E*/E_U] - 1).  E*/E_U per step = exp(logE_star - logE_U).
    ratio_inc = logE_star_inc - logE_U_inc  # per-step log(E*/E_U)
    # cumulative ratio at T in log domain, then the realized E_P[E*/E_U] is
    # the sample mean of the per-step exp-ratio;
    # we report the realized excess over 1.
    mean_ratio = float(np.mean(np.exp(np.clip(ratio_inc, -700, 700))))
    delta_b = max(0.0, mean_ratio - 1.0)
    # Delta_c = E_P[log(E*/E_U)] -- sample mean of per-step log-ratio.
    delta_c = float(np.mean(ratio_inc))
    return {
        "gamma": float(gamma), "beta": float(beta),
        "delta_a": delta_a, "delta_b": delta_b, "delta_c": delta_c,
        "cum_logE_U_final": float(cum_logE_U[-1]),
        "cum_logE_star_final": float(cum_logE_star[-1]),
        "logE_star_inc": logE_star_inc, "logE_U_inc": logE_U_inc,
    }


# --------------------------------------------------------------------------- #
# Pipeline.                                                                    #
# --------------------------------------------------------------------------- #


def run(cfg: RunConfig, data_dir: Path) -> dict:
    t0 = time.time()
    stream = load_criteo(cfg, data_dir)
    x = stream["x"]
    ctrl_rate = stream["ctrl_rate"]
    # composite-null base-rate grid anchored to the realized control rate
    p0_grid = sorted({float(np.clip(ctrl_rate * r, 1e-5, 0.5)) for r in cfg.p0_grid_rel})

    utilities: list[float | None] = [None, *list(cfg.gammas)]  # None == log
    # per-utility role-gap samples across the composite-null cells
    per_util: dict[str, dict] = {}
    # trajectory: the cumulative role-gap curves on a log horizon grid, for the
    # central p0 cell (closest to the realized control rate)
    central_p0 = min(p0_grid, key=lambda v: abs(v - ctrl_rate))
    horizons = log_steps(x.size, n=24)

    # precompute GRO increments per p0 (Ville crossing is computed per-utility below)
    gro_inc_by_p0 = {p0: gro_logE_increments(x, p0, cfg.laplace) for p0 in p0_grid}

    traj = {"horizons": horizons, "per_util": {}}

    for u in utilities:
        ukey = "log" if u is None else f"gamma_{u:g}"
        da, db, dc = [], [], []
        cross_rates = []
        cum_logE_U_finals = []
        for p0 in p0_grid:
            gi = gro_inc_by_p0[p0]
            rg = role_gaps_for_gamma(gi, x, p0, u, cfg.laplace)
            da.append(rg["delta_a"])
            db.append(rg["delta_b"])
            dc.append(rg["delta_c"])
            cum_logE_U_finals.append(rg["cum_logE_U_final"])
            # Ville crossing for this utility's e-process at this p0
            cum_logE_U = np.cumsum(rg["logE_U_inc"])
            tcross = ville_first_crossing(cum_logE_U, ALPHA)
            cross_rates.append(1.0 if tcross <= x.size else 0.0)
            if p0 == central_p0:
                # cumulative role gaps along the horizon grid (nested truncation reuse)
                cum_star = np.cumsum(rg["logE_star_inc"])
                cum_u = cum_logE_U
                da_curve, db_curve, dc_curve = [], [], []
                for h in horizons:
                    s = slice(0, h)
                    star_inc = rg["logE_star_inc"][s]
                    u_inc = rg["logE_U_inc"][s]
                    da_curve.append(float(np.mean(star_inc) - np.mean(u_inc)))
                    rr = star_inc - u_inc
                    db_curve.append(max(0.0, float(np.mean(np.exp(np.clip(rr, -700, 700)))) - 1.0))
                    dc_curve.append(float(np.mean(rr)))
                traj["per_util"][ukey] = {
                    "delta_a": da_curve, "delta_b": db_curve, "delta_c": dc_curve,
                    "cum_logE_star": cum_star[np.array(horizons) - 1].tolist(),
                    "cum_logE_U": cum_u[np.array(horizons) - 1].tolist(),
                }
        da = np.array(da)
        db = np.array(db)
        dc = np.array(dc)
        # BCa over the non-degenerate composite-null cells
        bca = {}
        for nm, arr in (("delta_a", da), ("delta_b", db), ("delta_c", dc)):
            pt, lo, hi = bca_bootstrap_mean(arr, n_boot=cfg.n_boot, seed=cfg.seed)
            bca[nm] = {"mean": pt, "ci_lo": lo, "ci_hi": hi}
        per_util[ukey] = {
            "gamma": u,
            "delta_a_cells": da.tolist(), "delta_b_cells": db.tolist(), "delta_c_cells": dc.tolist(),
            "bca": bca,
            "ville_crossing_rate": float(np.mean(cross_rates)),
            "all_three_zero": bool(max(np.max(np.abs(da)), np.max(db), np.max(np.abs(dc))) <= 1e-9),
        }

    # Headline: the log gaps are zero by definition; every non-log utility has a positive gap.
    log_zero = per_util["log"]["all_three_zero"]
    nonlog_break = all(
        not per_util[f"gamma_{g:g}"]["all_three_zero"] for g in cfg.gammas
    )
    # which role each gamma breaks (largest of the three normalized magnitudes)
    fingerprint = {}
    for g in cfg.gammas:
        d = per_util[f"gamma_{g:g}"]
        mags = {
            "delta_a": float(np.mean(np.abs(d["delta_a_cells"]))),
            "delta_b": float(np.mean(d["delta_b_cells"])),
            "delta_c": float(np.mean(np.abs(d["delta_c_cells"]))),
        }
        fingerprint[f"gamma_{g:g}"] = mags

    # The stream carries a real effect, so the crossing rate of the log e-process is the power
    # of the anytime-valid test.
    out = {
        "smoke": bool(cfg.smoke),
        "substitution_flag": False,
        "provenance": {
            "stream": stream["source"], "url": stream["url"],
            "n_treatment_events_used": int(x.size),
            "n_treatment_total": stream["n_trt_total"],
            "n_control_total": stream["n_ctrl_total"],
            "realized_treatment_conv_rate": stream["trt_rate"],
            "realized_control_conv_rate": stream["ctrl_rate"],
            "composite_null_p0_grid": p0_grid,
            "central_p0": central_p0,
        },
        "config": {
            "n_events": cfg.n_events, "gammas": list(cfg.gammas),
            "p0_grid_rel": list(cfg.p0_grid_rel), "laplace": cfg.laplace,
            "n_boot": cfg.n_boot, "seed": cfg.seed, "alpha": ALPHA,
        },
        "per_utility": per_util,
        "fingerprint_role_break": fingerprint,
        "headline": {
            "log_gaps_zero_by_definition": bool(log_zero),
            "all_nonlog_break_at_least_one": bool(nonlog_break),
            "only_log_has_all_three_gaps_zero": bool(log_zero and nonlog_break),
            "log_ville_crossing_rate": per_util["log"]["ville_crossing_rate"],
        },
        "trajectory": traj,
        "wall_time_sec": round(time.time() - t0, 2),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=FOLDER / "data",
                    help="folder holding criteo_uplift_subset.csv (default: data/)")
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the result is written; never results/")
    ap.add_argument("--smoke", action="store_true", help="a reduced configuration, for a quick check")
    args = ap.parse_args()
    cfg = RunConfig.smoke_cfg() if args.smoke else RunConfig()
    results = jsonable(run(cfg, args.data_dir))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{NAME}{'_smoke' if args.smoke else ''}.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    h = results["headline"]
    p = results["provenance"]
    print(f"done in {results['wall_time_sec']} s (smoke={args.smoke})")
    print(f"  stream: {p['stream']}, {p['n_treatment_events_used']} treatment events")
    print(f"  conversion rate: treatment {p['realized_treatment_conv_rate']:.5f}, "
          f"control {p['realized_control_conv_rate']:.5f}")
    print(f"  null base rates: {[round(v, 5) for v in p['composite_null_p0_grid']]}")
    print(f"  every non-log utility has a positive gap: {h['all_nonlog_break_at_least_one']}")
    print(f"  Ville crossing rate of the log e-process: {h['log_ville_crossing_rate']:.3f}")
    for k, v in results["per_utility"].items():
        b = v["bca"]
        print(f"    {k:>10}: Da={b['delta_a']['mean']:+.4g} Db={b['delta_b']['mean']:+.4g} "
              f"Dc={b['delta_c']['mean']:+.4g}  crossing rate={v['ville_crossing_rate']:.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
