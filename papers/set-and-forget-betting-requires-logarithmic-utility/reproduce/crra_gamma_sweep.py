r"""Anytime power as a continuous function of the CRRA parameter gamma.

Writes ``crra_gamma_sweep.json`` and ``crra_gamma_sweep_cells.jsonl``, the stored results
``crra_gamma_sweep.json`` and ``crra_gamma_sweep_cells.json`` in ``results/`` (the second holds
the same rows under a ``cells`` key).

The clinical replay (``clinical_replay_power.py``) reports the CRRA comparators at two values of
gamma, and two points cannot show a degradation. This script measures the curve, in two
formulations.

THE EXPONENT. The U_gamma-optimal e-variable solves max_E E_P[U_gamma(E)] s.t. E_Q[E] = 1 (P the
alternative, Q the null), whose first-order condition p U'(E) = lambda q gives

    E = (lambda q/p)^{1/(gamma-1)} = lambda' (p/q)^{1/(1-gamma)} = lambda' (E*)^{1/(1-gamma)},

so the exponent on E* is 1/(1-gamma), which equals 1 at gamma = 0, where the family passes
through the growth-rate-optimal e-variable. The exponent 1/(gamma-1) belongs to the portfolio
problem max E[U(X)] s.t. E[ZX] = x, with X = I(yZ) = (yZ)^{1/(gamma-1)} and
psi_gamma(r) = r I(r) = r^{gamma/(gamma-1)}.

  Arm A (tilt formulation). The clinical replay: colon trial replays against the plug-in control
    rate, with the CRRA e-process built as the power tilt (E*)^beta, beta = 1/(1-gamma),
    renormalized to be mean-one under the null.

  Arm B (betting-fraction formulation). The paired-difference design of
    ``numeraire_bakeoff.py``, where the CRRA comparator is the constant bet lambda maximizing
    E[U_gamma(1 + lambda(u - 1/2))], found by direct numerical optimization. No tilt exponent
    appears anywhere. It runs under a composite null with no nuisance parameter (pairing makes
    E[d] = 0 for every common base rate).

The checks fixed before the run:
  P1 as gamma -> 0 the Arm-A curve converges to the log power, since beta -> 1 and the tilt
     becomes the identity;
  P2 the in-hypothesis power (gamma < 1, gamma != 0) is at most the log power;
  P3 Arm B shows the same shape without using any exponent.
gamma near 1 is excluded: beta = 1/(1-gamma) diverges there.

The data are the colon trial (``colon_rct.csv``; ``data/fetch_data.py rdatasets``).

Run from this folder's parent: ``python reproduce/crra_gamma_sweep.py --out-dir <dir>``. It needs
numpy, scipy and pandas; ``--smoke`` runs a reduced configuration.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import clinical_replay_power as clinical
import numpy as np
from betting_baselines import (
    logcap_constant_lambda,
    oracle_crra_lambda,
    oracle_kelly_lambda,
)
from eprocess_common import jsonable, write_cells

FOLDER = Path(__file__).resolve().parents[1]
NAME = "crra_gamma_sweep"
# The stored run's seeds are seed + 25753, and the next three integers.
SEED_OFFSET = 25753

ALPHA = 0.05
LOG_THRESH = -np.log(ALPHA)
M = 0.5
SUPPORT = np.array([0.0, 0.5, 1.0])
_EPS = 1e-12


@dataclass
class RunConfig:
    horizon: int = 300
    n_seeds: int = 600
    horizon_b: int = 600
    n_seeds_b: int = 600
    # gamma grid: dense through the in-hypothesis window, sparse outside; the
    # band |1 - gamma| < 0.15 is omitted (beta = 1/(1-gamma) diverges there).
    gammas: tuple[float, ...] = field(default_factory=lambda: (
        -2.0, -1.0, -0.5, -0.25, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.85, 1.15, 1.25, 1.5, 2.0))
    # Arm B bet truncation.  The no-bankruptcy range for the paired support
    # {0, 1/2, 1} at m = 1/2 is |lambda| < 2, i.e. c < 1.  c = 0.5 (the default of
    # numeraire_bakeoff.py) pins the CRRA optimum ON the boundary for every gamma >= 0.5, so
    # the curve flattens at the edge and the degradation the experiment exists to
    # measure is hidden by the truncation rather than absent.  c = 0.9 leaves the
    # optimum interior for gamma <= 0.7; from gamma = 0.8 on the cap binds (six of
    # the 19 swept values), and `lambda_interior` records where.
    c_trunc: float = 0.9
    seed: int = 20260909
    smoke: bool = False

    @classmethod
    def smoke_cfg(cls) -> "RunConfig":
        return cls(horizon=120, n_seeds=40, horizon_b=120, n_seeds_b=40, smoke=True,
                   gammas=(-1.0, 0.0, 0.25, 0.5, 0.75, 1.5))


# --------------------------------------------------------------------------- #
# Arm A: the tilt formulation.                                                #
# --------------------------------------------------------------------------- #


def crra_tilt_logpath(X: np.ndarray, p0: float, gamma: float,
                      laplace: float = 1.0) -> np.ndarray:
    """CRRA-tilted e-process with beta = 1/(1-gamma).

    Everything else is the construction of clinical_replay_power.py: the running
    Laplace-smoothed plug-in phat, the analytic per-step normaliser under the
    Bernoulli null, accumulation in the log domain.
    """
    T = X.size
    cum_prev = np.concatenate(([0.0], np.cumsum(X[:-1])))
    ts = np.arange(T)
    phat = np.clip((cum_prev + laplace) / (ts + 2 * laplace), _EPS, 1 - _EPS)
    p0c = float(np.clip(p0, _EPS, 1 - _EPS))
    beta = 1.0 if gamma == 0.0 else 1.0 / (1.0 - gamma)
    log_g1 = np.log(phat / p0c)
    log_g0 = np.log((1 - phat) / (1 - p0c))
    a = np.log(p0c) + beta * log_g1
    b = np.log(1 - p0c) + beta * log_g0
    m = np.maximum(a, b)
    logZ = m + np.log(np.exp(a - m) + np.exp(b - m))
    inc = X * (beta * log_g1) + (1 - X) * (beta * log_g0) - logZ
    return np.cumsum(inc)


def anytime_power(paths_fn, pool: np.ndarray, T: int, B: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    rej = np.zeros(B, dtype=bool)
    tt = np.full(B, T + 1, dtype=int)
    for b in range(B):
        X = pool[rng.integers(0, pool.size, size=T)]
        run = np.maximum.accumulate(paths_fn(X)) >= LOG_THRESH
        rej[b] = run[-1]
        if run.any():
            tt[b] = int(np.argmax(run)) + 1
    p = float(rej.mean())
    se = float(np.sqrt(max(p * (1 - p), 1e-12) / B))
    fin = tt[tt <= T]
    return {"power": p, "ci95": [max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)],
            "ttr_mean": float(fin.mean()) if fin.size else float("nan"),
            "n": B}


# --------------------------------------------------------------------------- #
# Arm B: the betting-fraction formulation (no exponent anywhere).              #
# --------------------------------------------------------------------------- #


def pair_law(pA: float, pB: float) -> np.ndarray:
    return np.array([pB * (1 - pA), pA * pB + (1 - pA) * (1 - pB), pA * (1 - pB)])


def paired_power(poolA: np.ndarray, poolB: np.ndarray, lam: float, T: int,
                 B: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    rej = np.zeros(B, dtype=bool)
    for b in range(B):
        a = poolA[rng.integers(0, poolA.size, size=T)]
        bb = poolB[rng.integers(0, poolB.size, size=T)]
        u = (a - bb + 1.0) / 2.0
        rej[b] = bool((np.maximum.accumulate(
            logcap_constant_lambda(u, M, lam)) >= LOG_THRESH).any())
    p = float(rej.mean())
    se = float(np.sqrt(max(p * (1 - p), 1e-12) / B))
    return {"power": p, "ci95": [max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)],
            "n": B}


# --------------------------------------------------------------------------- #
# Pipeline.                                                                    #
# --------------------------------------------------------------------------- #


def run(cfg: RunConfig, data_dir: Path) -> dict:
    t0 = time.time()
    arms = clinical.load_colon_arms(data_dir)["arms"]
    p0 = float(arms["Obs"].mean())
    eff_pool = arms["Lev+5FU"]
    null_pool = arms["Obs"]
    sd = cfg.seed + SEED_OFFSET

    cells = []

    # --- reference: the log e-process on the same replays --------------------- #
    log_eff = anytime_power(lambda X: clinical.kelly_loge_path(X, p0),
                            eff_pool, cfg.horizon, cfg.n_seeds, sd)
    log_null = anytime_power(lambda X: clinical.kelly_loge_path(X, p0),
                             null_pool, cfg.horizon, cfg.n_seeds, sd + 1)

    # --- Arm A: the gamma sweep ----------------------------------------------- #
    # Each cell redraws the same replays (seeds sd and sd + 1), as the log reference does.
    armA = {}
    for g in cfg.gammas:
        eff = anytime_power(
            lambda X, g=g: crra_tilt_logpath(X, p0, g),
            eff_pool, cfg.horizon, cfg.n_seeds, sd)
        nul = anytime_power(
            lambda X, g=g: crra_tilt_logpath(X, p0, g),
            null_pool, cfg.horizon, cfg.n_seeds, sd + 1)
        beta = 1.0 if g == 0.0 else 1.0 / (1.0 - g)
        armA[f"{g:g}"] = {
            "gamma": float(g), "beta": float(beta),
            "power": eff["power"], "power_ci95": eff["ci95"],
            "ttr_mean": eff["ttr_mean"], "type_I": nul["power"],
            "in_hypothesis": bool(g < 1.0 and g != 0.0),
        }
        cells.append({
            "cell_id": f"armA_gamma{g:g}",
            "config": {"arm": "A_tilt", "gamma": float(g),
                       "beta": float(beta), "horizon": cfg.horizon,
                       "n_seeds": cfg.n_seeds, "p0": p0},
            "measurements": {"arm": "A_tilt", "gamma": float(g),
                             "beta": float(beta), "power": eff["power"],
                             "power_ci95": eff["ci95"], "type_I": nul["power"],
                             "ttr_mean": eff["ttr_mean"]},
            "wall_s": 0.0, "exit_status": "ok",
        })

    # --- Arm B: paired-difference, direct betting-fraction optimisation ------ #
    pA, pB = float(eff_pool.mean()), float(arms["Obs"].mean())
    law = pair_law(pA, pB)
    lam_kelly = oracle_kelly_lambda(SUPPORT, law, M, cfg.c_trunc)
    b_log = paired_power(eff_pool, arms["Obs"], lam_kelly, cfg.horizon_b,
                         cfg.n_seeds_b, sd + 2)
    armB = {}
    for g in cfg.gammas:
        lam = lam_kelly if g == 0.0 else oracle_crra_lambda(SUPPORT, law, M, g, cfg.c_trunc)
        pw = paired_power(eff_pool, arms["Obs"], lam, cfg.horizon_b, cfg.n_seeds_b, sd + 2)
        # null cell: pair the control arm with itself (p_A = p_B exactly)
        nl = paired_power(arms["Obs"], arms["Obs"], lam, cfg.horizon_b,
                          cfg.n_seeds_b, sd + 3)
        bound = 2.0 * cfg.c_trunc
        armB[f"{g:g}"] = {"gamma": float(g), "lambda": float(lam),
                          "power": pw["power"], "power_ci95": pw["ci95"],
                          "type_I": nl["power"],
                          "lambda_interior": bool(abs(abs(lam) - bound) > 1e-6),
                          "in_hypothesis": bool(g < 1.0 and g != 0.0)}
        cells.append({
            "cell_id": f"armB_gamma{g:g}",
            "config": {"arm": "B_fraction", "gamma": float(g), "lambda": float(lam),
                       "horizon": cfg.horizon_b, "n_seeds": cfg.n_seeds_b},
            "measurements": {"arm": "B_fraction", "gamma": float(g),
                             "lambda": float(lam), "power": pw["power"],
                             "power_ci95": pw["ci95"], "type_I": nl["power"]},
            "wall_s": 0.0, "exit_status": "ok",
        })

    # --- the checks fixed before the run -------------------------------------- #
    def near0(d):
        ks = sorted(d, key=lambda k: abs(d[k]["gamma"]))
        return [k for k in ks if d[k]["gamma"] != 0.0][0]

    kA = near0(armA)
    p1_gap = abs(armA[kA]["power"] - log_eff["power"])

    inh = [v for v in armA.values() if v["in_hypothesis"]]
    inhB = [v for v in armB.values() if v["in_hypothesis"]]
    gamma05 = armA.get("0.5", {}).get("power", float("nan"))

    out = {
        "smoke": bool(cfg.smoke),
        "substitution_flag": False,
        "provenance": {
            "stream": "Colon adjuvant-chemotherapy RCT (survival::colon)",
            "url": "https://vincentarelbundock.github.io/Rdatasets/csv/survival/colon.csv",
            "arms": {a: {"n": int(v.size), "rate": float(v.mean())} for a, v in arms.items()},
            "armA_null": f"plug-in point null p0 = observed Obs rate = {p0:.6f} "
                         "(the design of the clinical replay)",
            "armB_null": "paired difference d = X^A - X^B; E[d] = 0 under H0 for EVERY "
                         "common base rate, so no nuisance parameter is estimated",
        },
        "config": {"horizon": cfg.horizon, "n_seeds": cfg.n_seeds,
                   "horizon_b": cfg.horizon_b, "n_seeds_b": cfg.n_seeds_b,
                   "gammas": list(cfg.gammas), "alpha": ALPHA, "seed": cfg.seed},
        "reference_log": {"power": log_eff["power"], "power_ci95": log_eff["ci95"],
                          "ttr_mean": log_eff["ttr_mean"], "type_I": log_null["power"],
                          "armB_power": b_log["power"]},
        "armA_tilt": armA,
        "armB_fraction": armB,
        "headline": {
            "P1_gamma_to_0_matches_log": bool(p1_gap <= 0.05),
            "P1_gap": float(p1_gap),
            "P2_inhyp_at_most_log": bool(all(
                v["power"] <= log_eff["power"] + 0.02 for v in inh)),
            "P2_inhyp_power_range": [float(min(v["power"] for v in inh)),
                                     float(max(v["power"] for v in inh))] if inh else None,
            "P3_armB_inhyp_at_most_log": bool(all(
                v["power"] <= b_log["power"] + 0.02 for v in inhB)),
            "P3_armB_power_range": [float(min(v["power"] for v in inhB)),
                                    float(max(v["power"] for v in inhB))] if inhB else None,
            # As gamma -> 1 the CRRA-optimal bet approaches the no-bankruptcy bound
            # |lambda| = 2 (it passes the cap |lambda| = 1.8 near gamma = 0.77), and for
            # convex gamma > 1 the maximizer is an endpoint, so the cap binds from
            # gamma = 0.8 on.  The flat tail is the cap binding, not a measured plateau;
            # rows are marked so the interpretable region is explicit rather than implied.
            "P3_armB_all_inhyp_lambda_interior": bool(all(
                v["lambda_interior"] for v in armB.values() if v["in_hypothesis"])),
            "P3_armB_boundary_gammas": [v["gamma"] for v in armB.values()
                                        if not v["lambda_interior"]],
            "P3_armB_interior_power_range": (
                [float(min(v["power"] for v in inhB if v["lambda_interior"])),
                 float(max(v["power"] for v in inhB if v["lambda_interior"]))]
                if any(v["lambda_interior"] for v in inhB) else None),
            "gamma05_power": float(gamma05),
            "log_power": float(log_eff["power"]),
            "log_margin_over_gamma05": float(log_eff["power"] - gamma05),
            "type_I_max_over_all_cells": float(max(
                [v["type_I"] for v in armA.values()]
                + [v["type_I"] for v in armB.values()] + [log_null["power"]])),
        },
        "wall_time_sec": round(time.time() - t0, 2),
    }

    out["_cells"] = jsonable(cells)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=FOLDER / "data",
                    help="folder holding colon_rct.csv (default: data/)")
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
    print(f"  log reference power: {res['reference_log']['power']:.4f} "
          f"(type-I {res['reference_log']['type_I']:.4f})")
    print("\n  ARM A -- tilt formulation")
    print(f"  {'gamma':>7} {'beta':>10} {'power':>8} {'typeI':>7}")
    for k in sorted(res["armA_tilt"], key=lambda z: float(z)):
        c = res["armA_tilt"][k]
        mark = " *" if c["in_hypothesis"] else "  "
        print(f"  {c['gamma']:>7.2f}{mark}{c['beta']:>8.3f} {c['power']:>8.4f} {c['type_I']:>7.4f}")
    print(f"\n  ARM B -- betting-fraction (no exponent), log ref "
          f"{res['reference_log']['armB_power']:.4f}")
    print(f"  {'gamma':>7} {'lambda':>9} {'power':>8} {'typeI':>7}")
    for k in sorted(res["armB_fraction"], key=lambda z: float(z)):
        v = res["armB_fraction"][k]
        mark = " *" if v["in_hypothesis"] else "  "
        print(f"  {v['gamma']:>7.2f}{mark}{v['lambda']:>8.4f} {v['power']:>8.4f} "
              f"{v['type_I']:>7.4f}")
    print("\n  CHECKS")
    print(f"    P1 gamma->0 matches log      : {h['P1_gamma_to_0_matches_log']} "
          f"(gap {h['P1_gap']:.4f})")
    print(f"    P2 in-hyp <= log             : {h['P2_inhyp_at_most_log']} "
          f"range {h['P2_inhyp_power_range']}")
    print(f"    P3 Arm B in-hyp <= log       : {h['P3_armB_inhyp_at_most_log']} "
          f"range {h['P3_armB_power_range']}")
    print(f"    P3 Arm B in-hyp lam interior : {h['P3_armB_all_inhyp_lambda_interior']} "
          f"(leverage cap binds at gamma {h['P3_armB_boundary_gammas']})")
    print(f"    P3 Arm B interior-only range : {h['P3_armB_interior_power_range']}")
    print(f"    type-I max over all cells    : {h['type_I_max_over_all_cells']:.4f}")
    print(f"    log {h['log_power']:.4f} vs CRRA at gamma = 0.5 {h['gamma05_power']:.4f}")
    print(f"wrote {a.out_dir / (stem + '.json')} and {n_rows} rows to {a.out_dir / (stem + '_cells.jsonl')}")


if __name__ == "__main__":
    main()
