r"""Anytime power on replays of a real randomized trial: the colon adjuvant-chemotherapy trial.

Writes ``clinical_replay_power.json`` and ``clinical_replay_power_cells.jsonl``. The stored
results ``clinical_replay_power.json`` and ``clinical_replay_power_cells.json`` in ``results/`` are
this script's output for the reported run, with each CRRA series keyed by its gamma.

The data: the colon adjuvant-chemotherapy trial (Moertel et al., 1990), the ``colon`` dataset of
the R package ``survival``, with arms Observation, Levamisole and Levamisole+5-FU and a binary
recurrence endpoint. ``data/fetch_data.py rdatasets`` writes it to ``data/colon_rct.csv``. Each
arm contributes its per-patient recurrence indicators in id order; the observed recurrence rates
are Obs 0.56, Lev 0.55 and Lev+5FU 0.39.

Tests compared:
  * the plug-in Kelly (log) e-process, betting the running Laplace-smoothed rate;
  * a Wald SPRT, the simple-against-simple log-LR at a fixed alternative;
  * the uniform-prior mixture e-value, the Beta(1,1) marginal likelihood against the null;
  * non-log CRRA-score e-processes at gamma in {0.5, 1.5}.

The null is "no treatment effect": the arm's recurrence rate equals the control (Observation)
rate p0. Each treatment arm is tested against p0, and the type-I cell is the control arm tested
against its own rate. Each arm has about 300 patients, so each replay draws ``horizon`` patients
with replacement from the arm's recurrence indicators; ``n_seeds`` replays per arm give the
anytime power P[rejected by horizon t] at alpha = 0.05 and the time to rejection.

Run from this folder's parent: ``python reproduce/clinical_replay_power.py --out-dir <dir>``. It
needs numpy, scipy and pandas, and takes a few seconds; ``--smoke`` runs a reduced configuration.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from eprocess_common import jsonable, write_cells
from scipy.special import gammaln

FOLDER = Path(__file__).resolve().parents[1]
NAME = "clinical_replay_power"
DATA = FOLDER / "data"  # main() sets it from --data-dir

ALPHA = 0.05
LOG_THRESH = -np.log(ALPHA)
CRRA_GAMMAS = (0.5, 1.5)

# The seed of each cell's replay stream, by arm. These are the seeds of the reported run.
CELL_SEEDS = {"Obs": 83989, "Lev": 42195, "Lev+5FU": 68449}


@dataclass
class RunConfig:
    horizon: int = 300         # replay-stream length (patients per replay)
    n_seeds: int = 400         # replay streams per arm
    crra_gammas: tuple[float, ...] = CRRA_GAMMAS
    # Wald simple alternative: a FIXED, MIS-SPECIFIED "clinically meaningful
    # recurrence reduction" guess (0.45), not the realized arm rate.  In a real
    # sequential trial the true effect is unknown in advance; a Wald tuned to the
    # realized rate would be an oracle, while the plug-in Kelly test needs no such
    # knowledge.
    wald_p_star: float = 0.45
    n_boot: int = 2_000
    smoke: bool = False

    @classmethod
    def smoke_cfg(cls) -> RunConfig:
        return cls(horizon=100, n_seeds=20, n_boot=200, smoke=True)


# --------------------------------------------------------------------------- #
# Real-data loader: colon RCT per-arm recurrence streams.                     #
# --------------------------------------------------------------------------- #


def load_colon_arms(data_dir: Path | None = None) -> dict:
    import pandas as pd

    df = pd.read_csv((DATA if data_dir is None else data_dir) / "colon_rct.csv")
    rec = df[df["etype"] == 1].copy()  # recurrence endpoint
    rec = rec.sort_values("id")        # arrival order
    arms = {}
    for arm, g in rec.groupby("rx"):
        arms[str(arm)] = g["status"].to_numpy(dtype=np.float64)  # 1 = recurrence
    return {"arms": arms, "n_total": int(rec.shape[0])}


# --------------------------------------------------------------------------- #
# e-process and SPRT paths.                                                   #
# --------------------------------------------------------------------------- #


def kelly_loge_path(X: np.ndarray, p0: float, laplace: float = 1.0) -> np.ndarray:
    eps = 1e-12
    T = X.size
    cum_prev = np.concatenate(([0.0], np.cumsum(X[:-1])))
    ts = np.arange(T)
    phat = np.clip((cum_prev + laplace) / (ts + 2 * laplace), eps, 1 - eps)
    p0c = float(np.clip(p0, eps, 1 - eps))
    contrib = X * np.log(phat / p0c) + (1 - X) * np.log((1 - phat) / (1 - p0c))
    return np.cumsum(contrib)


def crra_loge_path(X: np.ndarray, p0: float, gamma: float, laplace: float = 1.0) -> np.ndarray:
    r"""Non-log CRRA-score e-process: the power-tilted GRO single-step e-value
    E_U propto (E*)^{1/(1-gamma)} renormalized to be a valid (mean-one) e-value
    under the null p0 each step.

    The U_gamma-optimal e-variable solves max_E E_P[U_gamma(E)] s.t. E_Q[E] = 1 (P the
    alternative, Q the null p0), whose first-order condition p U'(E) = lambda q gives

        E = (lambda q/p)^{1/(gamma-1)} = lambda' (p/q)^{1/(1-gamma)},

    so the exponent ON E* = p/q is 1/(1 - gamma), which equals 1 at gamma = 0.

    The exponent 1/(gamma-1) belongs to the portfolio problem max E[U(X)] s.t. E[ZX] = x,
    where X = I(yZ) = (yZ)^{1/(gamma-1)} and psi_gamma(r) = r I(r) = r^{gamma/(gamma-1)}.
    The two problems differ, and so do their exponents.
    """
    eps = 1e-12
    T = X.size
    cum_prev = np.concatenate(([0.0], np.cumsum(X[:-1])))
    ts = np.arange(T)
    phat = np.clip((cum_prev + laplace) / (ts + 2 * laplace), eps, 1 - eps)
    p0c = float(np.clip(p0, eps, 1 - eps))
    beta = 1.0 / (1.0 - gamma)
    log_g1 = np.log(phat / p0c)
    log_g0 = np.log((1 - phat) / (1 - p0c))
    a = np.log(p0c) + beta * log_g1
    b = np.log(1 - p0c) + beta * log_g0
    m = np.maximum(a, b)
    logZ = m + np.log(np.exp(a - m) + np.exp(b - m))
    inc = X * (beta * log_g1) + (1 - X) * (beta * log_g0) - logZ
    return np.cumsum(inc)


def wald_log_lr_path(X: np.ndarray, p0: float, p_star: float) -> np.ndarray:
    eps = 1e-12
    ps = float(np.clip(p_star, eps, 1 - eps))
    p0c = float(np.clip(p0, eps, 1 - eps))
    contrib = X * np.log(ps / p0c) + (1 - X) * np.log((1 - ps) / (1 - p0c))
    return np.cumsum(contrib)


def vw_loge_path(X: np.ndarray, p0: float) -> np.ndarray:
    r"""Uniform-prior mixture e-value: Beta(1,1) marginal likelihood vs the
    null p0.  log E_t = log B(S+1, t-S+1) - t*log(null-likelihood-geom-mean).
    Under a point null p0 the null log-likelihood is S*log p0 + (t-S)*log(1-p0)."""
    T = X.size
    S = np.cumsum(X)
    ts = np.arange(1, T + 1)
    eps = 1e-12
    p0c = float(np.clip(p0, eps, 1 - eps))
    log_mlh_alt = gammaln(S + 1) + gammaln(ts - S + 1) - gammaln(ts + 2)
    log_lh_null = S * np.log(p0c) + (ts - S) * np.log(1 - p0c)
    return log_mlh_alt - log_lh_null


# --------------------------------------------------------------------------- #
# Per-cell: one (arm, regime) replay set.                                     #
# --------------------------------------------------------------------------- #


def simulate_arm(pool: np.ndarray, p0: float, cfg: RunConfig, rng: np.random.Generator) -> dict:
    r"""Resample the arm's stored outcomes into B replay streams of length `horizon`,
    run the tests against null p0, and report anytime power and time to rejection.

    Each replay draws `horizon` patients with replacement from the arm's recurrence
    indicators, so it is i.i.d. Bernoulli at the arm's observed rate.
    """
    T = cfg.horizon
    tests = ["kelly", "wald", "vw"] + [f"crra_{g:g}" for g in cfg.crra_gammas]
    rej_by_t = {k: np.zeros((cfg.n_seeds, T), dtype=bool) for k in tests}
    rej_time = {k: np.full(cfg.n_seeds, T + 1, dtype=int) for k in tests}

    for b in range(cfg.n_seeds):
        idx = rng.integers(0, pool.size, size=T)
        X = pool[idx]
        paths = {
            "kelly": kelly_loge_path(X, p0),
            "wald": wald_log_lr_path(X, p0, cfg.wald_p_star),
            "vw": vw_loge_path(X, p0),
        }
        for g in cfg.crra_gammas:
            paths[f"crra_{g:g}"] = crra_loge_path(X, p0, g)
        for k, path in paths.items():
            run = np.maximum.accumulate(path) >= LOG_THRESH
            rej_by_t[k][b] = run
            if run.any():
                rej_time[k][b] = int(np.argmax(run)) + 1

    out = {}
    for k in tests:
        power_path = rej_by_t[k].mean(axis=0)
        finite = rej_time[k][rej_time[k] <= T]
        out[k] = {
            "power_at_T": float(power_path[-1]),
            "power_path": power_path.tolist(),
            "rej_time_mean": float(finite.mean()) if finite.size else float("nan"),
            "rej_time_median": float(np.median(finite)) if finite.size else float("nan"),
            "rej_rate": float((rej_time[k] <= T).mean()),
        }
    return out


def run_cell(arm: str, regime: str, pool: np.ndarray, p0: float, cfg: RunConfig) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(CELL_SEEDS[arm])
    res = simulate_arm(pool, p0, cfg, rng)
    return {
        "cell_id": f"{arm}_vs_p0_{p0:.3f}",
        "config": {"arm": arm, "regime": regime, "p0": float(p0),
                   "arm_rate": float(pool.mean()), "n_pool": int(pool.size)},
        "measurements": {
            "arm": arm, "regime": regime, "p0": float(p0),
            "arm_recurrence_rate": float(pool.mean()),
            "effect_size": float(pool.mean() - p0),
            "tests": res,
        },
        "wall_s": round(time.time() - t0, 3),
        "exit_status": "ok",
    }


# --------------------------------------------------------------------------- #
# Pipeline.                                                                    #
# --------------------------------------------------------------------------- #


def run(cfg: RunConfig) -> dict:
    t0 = time.time()
    data = load_colon_arms()
    arms = data["arms"]
    # control arm = Observation; its recurrence rate is the null base-rate p0
    ctrl = "Obs"
    p0 = float(arms[ctrl].mean())

    # cells: each arm tested against the control null p0 (the effect-size grid is
    # the across-arm recurrence-rate spread), PLUS the null cell (control vs its
    # own rate -> the type-I check).
    cells = []
    # null/type-I cell: control arm against its own rate (true effect 0)
    cells.append(run_cell(ctrl, "null", arms[ctrl], p0, cfg))
    # treatment arms against the control null
    for arm in arms:
        if arm == ctrl:
            continue
        cells.append(run_cell(arm, "treatment", arms[arm], p0, cfg))

    # headline: per-test anytime power at T and time to rejection; does the Kelly
    # test end with the highest anytime power across the effect-size grid?
    tests = ["kelly", "wald", "vw"] + [f"crra_{g:g}" for g in cfg.crra_gammas]
    # type-I control: rejection rate on the null cell must be <= alpha + tol
    null_cell = cells[0]
    type1 = {k: null_cell["measurements"]["tests"][k]["rej_rate"] for k in tests}
    type1_ok = {k: bool(type1[k] <= ALPHA + 0.03) for k in tests}

    # treatment cells: kelly anytime-power dominance
    treat_cells = [c for c in cells if c["measurements"]["regime"] == "treatment"]
    crra_keys = [f"crra_{g:g}" for g in cfg.crra_gammas]
    power_table = {}
    # (a) does the log e-process end with anytime power at least that of every
    # non-log CRRA score?
    kelly_dom_nonlog_count = 0
    # (b) effect-bearing arms only (where there is signal to detect): on those,
    # does Kelly dominate the non-log scores?
    effect_arms = 0
    for c in treat_cells:
        arm = c["measurements"]["arm"]
        tt = c["measurements"]["tests"]
        power_table[arm] = {k: tt[k]["power_at_T"] for k in tests}
        kelly_p = tt["kelly"]["power_at_T"]
        # only meaningful on arms with a detectable effect (kelly power > alpha)
        if kelly_p > ALPHA + 0.02:
            effect_arms += 1
            if all(kelly_p >= tt[k]["power_at_T"] - 1e-9 for k in crra_keys):
                kelly_dom_nonlog_count += 1
    kelly_dominates_nonlog = effect_arms > 0 and kelly_dom_nonlog_count == effect_arms

    # time to rejection per test: the rejection-conditional mean of each treatment arm,
    # averaged over the treatment arms
    ttr = {}
    for k in tests:
        vals = [c["measurements"]["tests"][k]["rej_time_mean"] for c in treat_cells
                if not np.isnan(c["measurements"]["tests"][k]["rej_time_mean"])]
        ttr[k] = float(np.mean(vals)) if vals else float("nan")

    out = {
        # The tilt of the CRRA series, each keyed by its gamma.
        "crra_tilt_convention": "E_star ** (1/(1-gamma))",
        "smoke": bool(cfg.smoke),
        "substitution_flag": False,
        "provenance": {
            "stream": "Colon adjuvant-chemotherapy RCT (survival::colon)",
            "url": "https://vincentarelbundock.github.io/Rdatasets/csv/survival/colon.csv",
            "n_patients_total": data["n_total"],
            "arms": {a: {"n": int(arms[a].size), "recurrence_rate": float(arms[a].mean())} for a in arms},
            "control_arm": ctrl, "null_p0": p0,
            "replay": "bootstrap resampling, with replacement, of each arm's binary recurrence outcomes; each replay is i.i.d. Bernoulli at that arm's observed rate",
        },
        "config": {
            "horizon": cfg.horizon, "n_seeds": cfg.n_seeds,
            "crra_gammas": list(cfg.crra_gammas), "wald_p_star": cfg.wald_p_star,
            "alpha": ALPHA, "cell_seeds": dict(CELL_SEEDS),
        },
        "type_I_error": {"rates": type1, "within_alpha": type1_ok,
                         "all_tests_control_type_I": bool(all(type1_ok.values()))},
        "anytime_power_at_T": power_table,
        "time_to_rejection_mean": ttr,
        "headline": {
            "kelly_dominates_nonlog_scores": bool(kelly_dominates_nonlog),
            "n_effect_arms_kelly_dominates_nonlog": int(kelly_dom_nonlog_count),
            "n_effect_bearing_arms": int(effect_arms),
            "kelly_pooled_ttr_below_misspecified_wald": bool(
                not np.isnan(ttr.get("kelly", np.nan)) and not np.isnan(ttr.get("wald", np.nan))
                and ttr["kelly"] < ttr["wald"]
            ),
            "kelly_vs_wald_pooled_ttr": {"kelly": ttr.get("kelly"), "wald": ttr.get("wald")},
            "all_tests_control_type_I": bool(all(type1_ok.values())),
            "interpretation": (
                ("On every effect-bearing arm the Kelly e-process ends with anytime power at least "
                 "that of each non-log CRRA score."
                 if kelly_dominates_nonlog else
                 "On some effect-bearing arm a non-log CRRA score ends with higher anytime power than "
                 "the Kelly e-process.")
                + " The pooled time to rejection averages each treatment arm's rejection-conditional "
                "mean over both treatment arms, so it does not compare the tests on the "
                "effect-bearing arm alone."
            ),
        },
        "per_cell": [
            {"cell_id": c["cell_id"], "arm": c["measurements"]["arm"],
             "regime": c["measurements"]["regime"],
             "effect_size": c["measurements"]["effect_size"],
             "kelly_power": c["measurements"]["tests"]["kelly"]["power_at_T"]}
            for c in cells
        ],
        "wall_time_sec": round(time.time() - t0, 2),
    }
    # keep the full power paths, for the figure
    out["trajectory"] = {
        c["measurements"]["arm"]: {
            "regime": c["measurements"]["regime"],
            "tests": {k: c["measurements"]["tests"][k]["power_path"] for k in tests},
        }
        for c in cells
    }
    return out, cells


def main() -> None:
    global DATA
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=FOLDER / "data",
                    help="folder holding colon_rct.csv (default: data/)")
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
    t1 = results["type_I_error"]
    print(f"done in {results['wall_time_sec']}s  (smoke={args.smoke})")
    print(f"  stream: {p['stream']}  n_patients={p['n_patients_total']}  "
          f"arms={ {a: round(v['recurrence_rate'], 3) for a, v in p['arms'].items()} }")
    print(f"  null p0 (control {p['control_arm']} recurrence rate): {p['null_p0']:.4f}")
    print(f"  rejection rate on the null cell (checked against {ALPHA} + 0.03):")
    for k, v in t1["rates"].items():
        print(f"    {k:>10}: {v:.4f}")
    print("  anytime power at T per treatment arm:")
    for arm, row in results["anytime_power_at_T"].items():
        print(f"    arm {arm}: " + "  ".join(f"{k}={row[k]:.3f}" for k in row))
    print("  pooled mean time to rejection per test (treatment arms):")
    print("    " + "  ".join(f"{k}={results['time_to_rejection_mean'][k]:.1f}"
                            for k in results["time_to_rejection_mean"]))
    print(f"  {h['interpretation']}")
    print(f"wrote {args.out_dir / (stem + '.json')} and {n_rows} rows to {args.out_dir / (stem + '_cells.jsonl')}")


if __name__ == "__main__":
    main()
