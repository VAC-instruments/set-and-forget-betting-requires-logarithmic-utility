r"""Log-optimal betting against betting baselines on two randomized trials and a pool of advertising tests.

Writes ``numeraire_bakeoff.json`` and ``numeraire_bakeoff_cells.jsonl``, the stored results
``numeraire_bakeoff.json`` and ``numeraire_bakeoff_cells.json`` in ``results/`` (the second holds
the same rows under a ``cells`` key).

THE NULL IS COMPOSITE, WITH NO NUISANCE PARAMETER. Rather than plug an estimated control rate p0
into a point null, the two arms are paired. For independent X^A, X^B ~ Bernoulli(p) the paired
difference d = X^A - X^B satisfies P(d=1) = P(d=-1) = p(1-p) for EVERY p, hence E[d] = 0 under
H0: p_A = p_B, uniformly over the whole composite null. Mapping u = (d+1)/2 in {0, 1/2, 1} gives a
[0,1]-bounded stream with null mean m = 1/2 and no nuisance parameter anywhere. Every baseline
below is then the bounded-mean betting problem at m = 1/2, and none needs to know p.

Each null cell pairs a real arm with ITSELF, drawing both legs independently from that arm's
stored outcomes, so p_A = p_B exactly and the null holds at that arm's observed rate. Across the
trials the observed rates span roughly 0.002 to 0.56, so the type-I sweep covers more than two orders
of magnitude of the nuisance parameter.

BASELINES (implemented in ``betting_baselines.py``, which cites their sources):

  * oracle Kelly         -- argmax_lambda E[log(1 + lambda(u - 1/2))] under the realized pair
                            law: the log-optimal constant bet.
  * Wald, correctly specified -- the exact conditional (McNemar) sequential LR on the discordant
                            pairs, with the odds parameter set to its realized value. Also free of
                            nuisance: given d != 0, P(d = +1) = 1/2 under H0 for every p.
  * Wald, mis-specified  -- the same test at a wrong guess of the odds.
  * aGRAPA               -- Waudby-Smith & Ramdas App. B.3.
  * GRAPA                -- Waudby-Smith & Ramdas App. B.2 eq. (48), exact root-finding.
  * ONS-m                -- Waudby-Smith & Ramdas App. B.5 Alg. 1.
  * universal portfolio  -- Cover / Cover-Ordentlich KT mixture.
  * mixture (Laplace)    -- the uniform-prior mixture.
  * CRRA U_gamma         -- the oracle constant bet maximizing E[U_gamma], U_gamma(x) =
                            x^gamma/gamma, log at the limit gamma -> 0.

GRAPA, aGRAPA and ONS estimate the log-optimal bet, so they are expected to approach oracle Kelly
once they have enough data, and the correctly specified Wald to match it (a point alternative
makes the likelihood ratio the growth-optimal bet). Bets that maximize a non-log utility converge
to a different point.

The data are the colon trial and the diabetic retinopathy trial (``colon_rct.csv`` and
``diabetic_rct.csv``, the ``colon`` and ``diabetic`` datasets of the R package ``survival``) and
the Criteo subsample (``criteo_uplift_subset.csv``); ``data/fetch_data.py`` writes all three.

Run from this folder's parent: ``python reproduce/numeraire_bakeoff.py --out-dir <dir>``. It needs
numpy, scipy and pandas; ``--smoke`` runs a reduced configuration on the colon trial.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from betting_baselines import (
    capital_from_lambdas,
    lambda_agrapa,
    lambda_grapa,
    lambda_ons,
    logcap_constant_lambda,
    logcap_mixture_laplace,
    logcap_universal_portfolio,
    oracle_crra_lambda,
    oracle_kelly_lambda,
)
from eprocess_common import jsonable, write_cells

FOLDER = Path(__file__).resolve().parents[1]
NAME = "numeraire_bakeoff"

ALPHA = 0.05
LOG_THRESH = -np.log(ALPHA)
M = 0.5
SUPPORT = np.array([0.0, 0.5, 1.0])


@dataclass
class RunConfig:
    horizon: int = 600
    n_seeds: int = 600
    n_seeds_grapa: int = 120     # GRAPA root-finds at every step, so it runs on fewer replays
    crra_gammas: tuple[float, ...] = (-1.0, 0.25, 0.5, 0.75)
    wald_misspec_odds: float = 0.60
    c_trunc: float = 0.5
    seed: int = 20260909
    smoke: bool = False
    streams: tuple[str, ...] = field(default_factory=lambda: (
        "colon", "criteo_visit", "criteo_conversion", "diabetic"))

    @classmethod
    def smoke_cfg(cls) -> "RunConfig":
        return cls(horizon=120, n_seeds=30, n_seeds_grapa=10, smoke=True,
                   streams=("colon",))


# --------------------------------------------------------------------------- #
# Real-data loaders: three public randomized trials -> per-arm binary pools.   #
# --------------------------------------------------------------------------- #


def load_streams(cfg: RunConfig, data_dir: Path) -> dict:
    import pandas as pd

    out: dict[str, dict] = {}

    if "colon" in cfg.streams:
        df = pd.read_csv(data_dir / "colon_rct.csv")
        rec = df[df["etype"] == 1].sort_values("id")
        arms = {str(a): g["status"].to_numpy(np.float64)
                for a, g in rec.groupby("rx")}
        out["colon"] = {
            "arms": arms, "treat": "Lev+5FU", "control": "Obs",
            "source": "Colon adjuvant-chemotherapy RCT (survival::colon)",
            "url": "https://vincentarelbundock.github.io/Rdatasets/csv/survival/colon.csv",
            "endpoint": "recurrence",
        }

    if "criteo_visit" in cfg.streams or "criteo_conversion" in cfg.streams:
        cr = pd.read_csv(data_dir / "criteo_uplift_subset.csv")
        for ep in ("visit", "conversion"):
            key = f"criteo_{ep}"
            if key not in cfg.streams:
                continue
            arms = {
                "treated": cr.loc[cr["treatment"] == 1, ep].to_numpy(np.float64),
                "control": cr.loc[cr["treatment"] == 0, ep].to_numpy(np.float64),
            }
            out[key] = {
                "arms": arms, "treat": "treated", "control": "control",
                "source": "Criteo Uplift Prediction Dataset v2.1 (subset)",
                "url": "https://huggingface.co/datasets/criteo/criteo-uplift",
                "endpoint": ep,
            }

    if "diabetic" in cfg.streams:
        db = pd.read_csv(data_dir / "diabetic_rct.csv").sort_values("id")
        arms = {
            "treated_eye": db.loc[db["trt"] == 1, "status"].to_numpy(np.float64),
            "untreated_eye": db.loc[db["trt"] == 0, "status"].to_numpy(np.float64),
        }
        out["diabetic"] = {
            "arms": arms, "treat": "treated_eye", "control": "untreated_eye",
            "source": "Diabetic Retinopathy Study (survival::diabetic)",
            "url": "https://vincentarelbundock.github.io/Rdatasets/csv/survival/diabetic.csv",
            "endpoint": "visual_loss",
        }

    return out


# --------------------------------------------------------------------------- #
# Paired-difference construction.                                             #
# --------------------------------------------------------------------------- #


def pair_law(pA: float, pB: float) -> np.ndarray:
    """Law of u = (X^A - X^B + 1)/2 on SUPPORT for independent Bernoulli arms."""
    return np.array([pB * (1 - pA), pA * pB + (1 - pA) * (1 - pB), pA * (1 - pB)])


def draw_paired(poolA: np.ndarray, poolB: np.ndarray, T: int,
                rng: np.random.Generator) -> np.ndarray:
    a = poolA[rng.integers(0, poolA.size, size=T)]
    b = poolB[rng.integers(0, poolB.size, size=T)]
    return (a - b + 1.0) / 2.0


# --------------------------------------------------------------------------- #
# Wald on the discordant (McNemar) subsequence -- nuisance-free by conditioning #
# --------------------------------------------------------------------------- #


def wald_discordant_logpath(u: np.ndarray, odds_alt: float) -> np.ndarray:
    """Sequential LR of P(d=+1 | d != 0) = odds_alt against the H0 value 1/2.

    Given a discordant pair, P(d = +1 | d != 0) = 1/2 under H0 for EVERY common
    base rate, so this is exactly nuisance-free.  Concordant pairs contribute
    nothing (their conditional law is degenerate under both hypotheses), so the
    log-LR is flat across them; the returned path is indexed by t on the ORIGINAL
    stream so it is directly comparable with the other e-processes.
    """
    eps = 1e-12
    o = float(np.clip(odds_alt, eps, 1 - eps))
    inc = np.zeros(u.size)
    up = u > 0.75      # d = +1
    dn = u < 0.25      # d = -1
    inc[up] = np.log(o / 0.5)
    inc[dn] = np.log((1 - o) / 0.5)
    return np.cumsum(inc)


def realized_discordant_odds(pA: float, pB: float) -> float:
    num = pA * (1 - pB)
    den = pA * (1 - pB) + pB * (1 - pA)
    return float(num / den) if den > 0 else 0.5


# --------------------------------------------------------------------------- #
# One cell = one (stream, regime) replay set across every baseline.           #
# --------------------------------------------------------------------------- #


def run_cell(name: str, poolA: np.ndarray, poolB: np.ndarray, regime: str,
             cfg: RunConfig) -> dict:
    t0 = time.time()
    # zlib.crc32, not hash(): Python salts str hashing per process (PYTHONHASHSEED),
    # so hash()-derived seeds make the run irreproducible across invocations.
    rng = np.random.default_rng(cfg.seed + zlib.crc32((name + regime).encode()) % 100000)
    T = cfg.horizon
    pA, pB = float(poolA.mean()), float(poolB.mean())
    law = pair_law(pA, pB)

    lam_kelly = oracle_kelly_lambda(SUPPORT, law, M, cfg.c_trunc)
    lam_crra = {g: oracle_crra_lambda(SUPPORT, law, M, g, cfg.c_trunc)
                for g in cfg.crra_gammas}
    odds_true = realized_discordant_odds(pA, pB)

    tests = (["kelly_oracle", "wald_correct", "wald_misspec", "agrapa", "ons",
              "grapa", "univ_portfolio", "mixture_laplace"]
             + [f"crra_{g:g}" for g in cfg.crra_gammas])
    rej_by_t = {k: np.zeros((cfg.n_seeds, T), dtype=bool) for k in tests}
    rej_time = {k: np.full(cfg.n_seeds, T + 1, dtype=int) for k in tests}
    term_lam = {"agrapa": [], "ons": [], "grapa": []}

    for b in range(cfg.n_seeds):
        u = draw_paired(poolA, poolB, T, rng)
        paths = {
            "kelly_oracle": logcap_constant_lambda(u, M, lam_kelly),
            "wald_correct": wald_discordant_logpath(u, odds_true),
            "wald_misspec": wald_discordant_logpath(u, cfg.wald_misspec_odds),
            "univ_portfolio": logcap_universal_portfolio(u, M, cfg.c_trunc),
            "mixture_laplace": logcap_mixture_laplace(u, M, cfg.c_trunc),
        }
        la = lambda_agrapa(u, M, cfg.c_trunc)
        lo = lambda_ons(u, M, cfg.c_trunc)
        paths["agrapa"] = capital_from_lambdas(u, M, la)
        paths["ons"] = capital_from_lambdas(u, M, lo)
        term_lam["agrapa"].append(float(la[-1]))
        term_lam["ons"].append(float(lo[-1]))
        if b < cfg.n_seeds_grapa:
            lg = lambda_grapa(u, M, cfg.c_trunc)
            paths["grapa"] = capital_from_lambdas(u, M, lg)
            term_lam["grapa"].append(float(lg[-1]))
        for g in cfg.crra_gammas:
            paths[f"crra_{g:g}"] = logcap_constant_lambda(u, M, lam_crra[g])

        for k, path in paths.items():
            run = np.maximum.accumulate(path) >= LOG_THRESH
            rej_by_t[k][b] = run
            if run.any():
                rej_time[k][b] = int(np.argmax(run)) + 1

    out_tests = {}
    for k in tests:
        n_eff = cfg.n_seeds_grapa if k == "grapa" else cfg.n_seeds
        rb = rej_by_t[k][:n_eff]
        rt = rej_time[k][:n_eff]
        power = rb[:, -1].mean()
        se = float(np.sqrt(max(power * (1 - power), 1e-12) / max(n_eff, 1)))
        finite = rt[rt <= T]
        out_tests[k] = {
            "power_at_T": float(power),
            "power_ci95": [float(max(0.0, power - 1.96 * se)),
                           float(min(1.0, power + 1.96 * se))],
            "power_path": rb.mean(axis=0).tolist(),
            "n_replays": int(n_eff),
            "rej_time_mean": float(finite.mean()) if finite.size else float("nan"),
            "rej_time_median": float(np.median(finite)) if finite.size else float("nan"),
            "rej_rate": float((rt <= T).mean()),
        }

    return {
        "cell_id": f"{name}_{regime}",
        "config": {
            "stream": name, "regime": regime, "horizon": T,
            "n_seeds": cfg.n_seeds, "n_seeds_grapa": cfg.n_seeds_grapa,
            "pA": pA, "pB": pB, "c_trunc": cfg.c_trunc,
            "wald_misspec_odds": cfg.wald_misspec_odds,
        },
        "measurements": {
            "stream": name, "regime": regime,
            "rate_A": pA, "rate_B": pB, "rate_diff": pA - pB,
            "oracle_kelly_lambda": float(lam_kelly),
            "oracle_crra_lambda": {f"{g:g}": float(v) for g, v in lam_crra.items()},
            "discordant_odds_true": odds_true,
            "terminal_lambda_mean": {k: (float(np.mean(v)) if v else float("nan"))
                                     for k, v in term_lam.items()},
            "tests": out_tests,
        },
        "wall_s": round(time.time() - t0, 3),
        "exit_status": "ok",
    }


# --------------------------------------------------------------------------- #
# Pipeline.                                                                    #
# --------------------------------------------------------------------------- #


def run(cfg: RunConfig, data_dir: Path) -> tuple[dict, list[dict]]:
    t0 = time.time()
    streams = load_streams(cfg, data_dir)
    cells = []

    for name, sp in streams.items():
        arms = sp["arms"]
        A, B = arms[sp["treat"]], arms[sp["control"]]
        cells.append(run_cell(name, A, B, "effect", cfg))
        # Composite-null cells: pair each real arm with ITSELF, drawing both legs
        # independently from the SAME pool.  Then p_A = p_B EXACTLY (they are the
        # same number, that arm's observed rate), so E[d] = 0 exactly and the cell
        # realizes H0 at that arm's base rate with no nuisance parameter estimated
        # or plugged in anywhere.  Across streams the observed rates span more than
        # two orders of magnitude, giving a sweep of the composite null.
        #
        # A half-split would not do: pairing pool[:h] against pool[h:] leaves the
        # two legs with DIFFERENT empirical rates, so the cell is null only up to
        # the half-split difference, and the oracle arms (which see the realized
        # pair law) could bet on that difference.
        for arm_name, pool in arms.items():
            if pool.size < 40:
                continue
            cells.append(run_cell(f"{name}[{arm_name}]", pool, pool, "null", cfg))

    tests = list(cells[0]["measurements"]["tests"].keys())
    eff = [c for c in cells if c["measurements"]["regime"] == "effect"]
    nul = [c for c in cells if c["measurements"]["regime"] == "null"]

    type1 = {k: {c["measurements"]["stream"]:
                 c["measurements"]["tests"][k]["rej_rate"] for c in nul}
             for k in tests}
    type1_max = {k: (max(v.values()) if v else float("nan")) for k, v in type1.items()}
    type1_ok = {k: bool(type1_max[k] <= ALPHA + 0.03) for k in tests}

    power_tab = {c["measurements"]["stream"]:
                 {k: c["measurements"]["tests"][k]["power_at_T"] for k in tests}
                 for c in eff}

    # --- the comparisons with oracle Kelly ---------------------------------- #
    TIE = 0.02
    ties_kelly, beats_kelly, loses_kelly = {}, {}, {}
    for k in tests:
        if k == "kelly_oracle":
            continue
        d = [c["measurements"]["tests"][k]["power_at_T"]
             - c["measurements"]["tests"]["kelly_oracle"]["power_at_T"] for c in eff]
        ties_kelly[k] = int(sum(abs(x) <= TIE for x in d))
        beats_kelly[k] = int(sum(x > TIE for x in d))
        loses_kelly[k] = int(sum(x < -TIE for x in d))

    # a correctly specified Wald IS the growth-optimal
    # bet on the discordant subsequence, so it should track oracle Kelly closely.
    wald_kelly_absdiff = [abs(c["measurements"]["tests"]["wald_correct"]["power_at_T"]
                              - c["measurements"]["tests"]["kelly_oracle"]["power_at_T"])
                          for c in eff]
    # adaptive-rule convergence to the log-optimal bet
    lam_conv = {c["measurements"]["stream"]: {
        "oracle_kelly_lambda": c["measurements"]["oracle_kelly_lambda"],
        "terminal_lambda_mean": c["measurements"]["terminal_lambda_mean"],
    } for c in eff}
    crra_dominated = {}
    for g in cfg.crra_gammas:
        k = f"crra_{g:g}"
        crra_dominated[k] = int(sum(
            c["measurements"]["tests"]["kelly_oracle"]["power_at_T"]
            >= c["measurements"]["tests"][k]["power_at_T"] - 1e-9 for c in eff))

    out = {
        "smoke": bool(cfg.smoke),
        "substitution_flag": False,
        "provenance": {
            "streams": {n: {"source": s["source"], "url": s["url"],
                            "endpoint": s["endpoint"],
                            "arms": {a: {"n": int(p.size), "rate": float(p.mean())}
                                     for a, p in s["arms"].items()}}
                        for n, s in streams.items()},
            "null_construction": (
                "paired difference d = X^A - X^B, E[d] = 0 under H0: p_A = p_B for "
                "EVERY common base rate p, so the null needs no nuisance parameter; "
                "the oracle log bet, the CRRA bets and the correctly specified Wald are "
                "set from the two arms' observed rates"),
            "null_cells": (
                "each real arm paired with ITSELF (both legs drawn independently, with "
                "replacement, from that arm's stored outcomes), so p_A = p_B exactly and "
                "H0 holds exactly at that arm's observed rate"),
        },
        "config": {
            "horizon": cfg.horizon, "n_seeds": cfg.n_seeds,
            "n_seeds_grapa": cfg.n_seeds_grapa, "alpha": ALPHA, "m": M,
            "c_trunc": cfg.c_trunc, "crra_gammas": list(cfg.crra_gammas),
            "wald_misspec_odds": cfg.wald_misspec_odds, "seed": cfg.seed,
            "tie_threshold": TIE,
        },
        "type_I_error": {"per_test_per_null_cell": type1, "max_over_null_cells": type1_max,
                         "within_alpha_plus_0.03": type1_ok,
                         "all_tests_within_alpha_plus_0.03": bool(all(type1_ok.values()))},
        "anytime_power_at_T": power_tab,
        "headline": {
            "n_effect_streams": len(eff),
            "ties_with_kelly": ties_kelly,
            "beats_kelly": beats_kelly,
            "loses_to_kelly": loses_kelly,
            "wald_correct_vs_kelly_max_abs_power_diff": float(max(wald_kelly_absdiff))
            if wald_kelly_absdiff else float("nan"),
            "adaptive_lambda_convergence": lam_conv,
            "crra_dominated_by_kelly_count": crra_dominated,
        },
        "trajectory": {c["measurements"]["stream"] + "|" + c["measurements"]["regime"]: {
            "tests": {k: c["measurements"]["tests"][k]["power_path"] for k in tests}}
            for c in cells},
        "wall_time_sec": round(time.time() - t0, 2),
    }
    return out, cells


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=FOLDER / "data",
                    help="folder holding colon_rct.csv, diabetic_rct.csv and criteo_uplift_subset.csv")
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the results are written; never results/")
    ap.add_argument("--smoke", action="store_true", help="a reduced configuration, for a quick check")
    a = ap.parse_args()
    cfg = RunConfig.smoke_cfg() if a.smoke else RunConfig()
    res, cells = run(cfg, a.data_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{NAME}{'_smoke' if a.smoke else ''}"
    (a.out_dir / f"{stem}.json").write_text(json.dumps(jsonable(res), indent=2) + "\n")
    n_rows = write_cells(a.out_dir / f"{stem}_cells.jsonl", cells, smoke=a.smoke)
    h = res["headline"]
    print(f"done in {res['wall_time_sec']}s (smoke={a.smoke})")
    print("  type-I max over the null cells:")
    for k, v in res["type_I_error"]["max_over_null_cells"].items():
        ok = res["type_I_error"]["within_alpha_plus_0.03"][k]
        print(f"    {k:>18}: {v:.4f} ({'within alpha + 0.03' if ok else 'above alpha + 0.03'})")
    print("  anytime power at T:")
    for s, row in res["anytime_power_at_T"].items():
        print(f"    {s}:")
        for k, v in row.items():
            print(f"        {k:>18}: {v:.4f}")
    print(f"  vs oracle Kelly  ties={h['ties_with_kelly']}")
    print(f"                   beats={h['beats_kelly']}")
    print(f"                   loses={h['loses_to_kelly']}")
    print(f"  |wald_correct - kelly| max power diff: {h['wald_correct_vs_kelly_max_abs_power_diff']:.5f}")
    print("  adaptive bets vs oracle Kelly bet:")
    for s, d in h["adaptive_lambda_convergence"].items():
        print(f"    {s}: oracle={d['oracle_kelly_lambda']:+.4f} "
              + " ".join(f"{k}={v:+.4f}" for k, v in d["terminal_lambda_mean"].items()))
    print(f"  CRRA dominated by Kelly (count of effect streams): {h['crra_dominated_by_kelly_count']}")
    print(f"wrote {a.out_dir / (stem + '.json')} and {n_rows} rows to {a.out_dir / (stem + '_cells.jsonl')}")


if __name__ == "__main__":
    main()
