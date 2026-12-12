"""The numerical checks that separate the logarithm from the power utilities.

For a candidate utility U with inverse marginal utility I, write psi(r) = r I(r).
The paper proves that, among smooth strictly concave Inada utilities, only the
logarithm makes psi affine, and that this is what keeps a log-optimal plan
optimal at every earlier horizon. The checks below compute the quantities that
separate U = log from the power utilities U_gamma(x) = x^gamma / gamma:

growth_rate
    On i.i.d. Bernoulli(p) data against the null Bernoulli(1/2), the growth rate
    T^{-1} E[log E*_T] of the growth-rate-optimal e-variable, against the relative
    entropy of Bernoulli(p) from Bernoulli(1/2). Monte Carlo, seeded.
horizon_stability_gap
    The mean absolute Jensen gap psi(r) - lam psi(u) - (1 - lam) psi(v), with
    r = lam u + (1 - lam) v, over random tuples (u, v, lam) in
    [0.5, 2]^2 x [0.1, 0.9]: at five sampled exponents (with BCa 95% intervals)
    and on a dense grid of exponents. Zero at U = log, where psi is constant.
value_of_information_sweep
    The log-wealth slope at unit wealth of the value of side information in a
    two-component Bernoulli market, across tree depths and target mutual
    information levels. Every expectation is a finite sum over the count of ones,
    so nothing is sampled. Zero at U = log.
triple_identification
    On Bernoulli streams, the shortfalls of E_gamma, proportional to E*^{1/(1-gamma)}
    and normalized under the null, from the growth-rate-optimal role (Delta_a), the
    numeraire role (Delta_b) and the log-dominance role (Delta_c). Monte Carlo, seeded.
    Zero at U = log.
truncation_mismatch
    The L1 distance between the replication value of the horizon-T optimum of
    U_{0.5} and the horizon-t optimum, in closed form, on a binomial, a lognormal
    and a mixed market. Zero at U = log on all three, and zero in exact arithmetic for U_{0.5} on
    the two markets with independent increments; the stored values there are at
    most 5e-16.

At U = log every quantity except the growth rate is zero by the algebra of the
logarithm, so those entries are written as zeros rather than computed. One field
is the exception: each value-of-information log row also holds the value of side
information at unit wealth, which at U = log equals the mutual information and is
computed.

Run:
    python reproduce/rigidity_diagnostics.py                 # writes results/rigidity_diagnostics.json
    python reproduce/rigidity_diagnostics.py --out other.json

It takes a few seconds on one CPU core. At the default seed, a rerun on the
same system writes the same file. On another system the last digits can
differ.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import bootstrap

SEED = 42


# ── growth rate ──────────────────────────────────────────────────────


def kl_bernoulli(p: float, q: float) -> float:
    """Relative entropy of Bernoulli(p) from Bernoulli(q), in nats."""
    if p in (0.0, 1.0):
        return 0.0 if p == q else float("inf")
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def growth_rate(seed: int = SEED, T: int = 1000, B: int = 200, p_alts=(0.3, 0.5, 0.7)) -> dict:
    """Empirical growth rate of the growth-rate-optimal e-variable against its relative entropy."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in p_alts:
        kl_pred = 0.0 if p == 0.5 else kl_bernoulli(p, 0.5)
        bits = rng.binomial(1, p, size=(B, T)).astype(np.int8)
        log_ratio = np.where(
            bits == 1,
            math.log(p / 0.5) if p > 0 else 0.0,
            math.log((1 - p) / 0.5) if p < 1 else 0.0,
        )
        emp_rate = log_ratio.sum(axis=1).mean() / T
        rel_err = abs(emp_rate - kl_pred) / kl_pred if kl_pred > 0 else abs(emp_rate)
        rows.append({"p": p, "predicted_kl_nats": kl_pred, "empirical_rate": float(emp_rate),
                     "relative_error": float(rel_err)})
    return {"config": {"seed": seed, "T": T, "B": B, "p_alts": list(p_alts), "p_null": 0.5},
            "rows": rows}


# ── horizon-stability gap ────────────────────────────────────────────


def psi_crra(r: float, gamma: float) -> float:
    """psi(r) = r I(r) for U_gamma(x) = x^gamma / gamma, which is r^{gamma/(gamma-1)}."""
    if gamma in (0.0, 1.0):
        raise ValueError("gamma must differ from 0 and 1")
    return r ** (gamma / (gamma - 1))


def abs_gap_draws(gamma: float, seed: int, n_tuples: int) -> np.ndarray:
    """|psi(r) - lam psi(u) - (1 - lam) psi(v)| over the seeded tuples (u, v, lam)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.5, 2.0, size=n_tuples)
    v = rng.uniform(0.5, 2.0, size=n_tuples)
    lam = rng.uniform(0.1, 0.9, size=n_tuples)
    r = lam * u + (1 - lam) * v
    delta = (
        np.array([psi_crra(x, gamma) for x in r])
        - lam * np.array([psi_crra(x, gamma) for x in u])
        - (1 - lam) * np.array([psi_crra(x, gamma) for x in v])
    )
    return np.abs(delta)


def bca_interval(values: np.ndarray, seed: int) -> tuple[float, float | None, float | None]:
    """Mean and the half-widths below and above it of a BCa 95% interval (5000 resamples)."""
    point = float(np.mean(values))
    if values.size < 8 or float(np.ptp(values)) == 0.0:
        return point, None, None
    res = bootstrap((values,), np.mean, confidence_level=0.95, method="BCa", n_resamples=5000,
                    random_state=np.random.default_rng(seed))
    return point, point - float(res.confidence_interval.low), float(res.confidence_interval.high) - point


def horizon_stability_gap(seed: int = SEED, n_tuples: int = 4096,
                          gammas=(0.25, 0.5, 0.75, 1.5, 2.0)) -> dict:
    """The mean absolute gap at the sampled exponents and on a dense exponent grid."""
    dense = np.concatenate([np.linspace(0.05, 0.95, 60), np.linspace(1.05, 2.0, 60)])
    dense_mean = [float(np.mean(abs_gap_draws(float(g), seed, n_tuples))) for g in dense]
    points = []
    for g in gammas:
        draws = abs_gap_draws(float(g), seed, n_tuples)
        point, lo, hi = bca_interval(draws, seed=seed + int(round(g * 100)))
        points.append({"gamma": float(g), "mean_abs_gap": point, "ci_below": lo, "ci_above": hi,
                       "max_abs_gap": float(np.max(draws))})
    return {"config": {"seed": seed, "n_tuples": n_tuples, "u_range": [0.5, 2.0], "v_range": [0.5, 2.0],
                       "lambda_range": [0.1, 0.9], "gammas": list(gammas), "ci_level": 0.95,
                       "bootstrap_resamples": 5000},
            "log": {"mean_abs_gap": 0.0},
            "points": points,
            "dense": {"gamma": [float(g) for g in dense], "mean_abs_gap": dense_mean}}


# ── value-of-information sweep ───────────────────────────────────────


def _logsumexp(a: np.ndarray) -> float:
    m = float(np.max(a))
    return m + math.log(float(np.sum(np.exp(a - m))))


def _market(T: int, p_alt: float) -> dict:
    """Exact law of the two-component market over the count k of ones."""
    k = np.arange(T + 1)
    log_c = np.array([math.lgamma(T + 1) - math.lgamma(j + 1) - math.lgamma(T - j + 1) for j in range(T + 1)])
    log_p0 = log_c + T * math.log(0.5)
    log_p1 = log_c + k * math.log(p_alt) + (T - k) * math.log1p(-p_alt)
    log_q = log_c - T * math.log(2.0)
    log_po = np.logaddexp(log_p0, log_p1) + math.log(0.5)
    return {"logP0": log_p0, "logP1": log_p1, "logQ": log_q, "logPO": log_po}


def _exact_mi(m: dict) -> float:
    """I(F_T; G) for the label G uniform on {0, 1}."""
    return sum(0.5 * float(np.sum(np.exp(lg) * (lg - m["logPO"]))) for lg in (m["logP0"], m["logP1"]))


def _p_alt_for_mi(T: int, target: float) -> float:
    """The alternative rate at which the exact I(F_T; G) equals ``target`` (bisection)."""
    lo, hi = 0.5, 0.99
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _exact_mi(_market(T, mid)) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def value_of_information_sweep(info_levels=(0.001, 0.005, 0.01, 0.02, 0.05, 0.1),
                               tree_depths=(4, 8, 16, 32), gammas=(0.25, 0.5, 0.75)) -> dict:
    """Log-wealth slope s_gamma = gamma c_gamma at unit wealth, c_gamma = (A_G^{1-gamma} - A_F^{1-gamma}) / gamma."""
    rows = []
    for target in info_levels:
        for T in tree_depths:
            p_alt = _p_alt_for_mi(T, target)
            m = _market(T, p_alt)
            mi = _exact_mi(m)
            base = {"info_level_nats": target, "T": T, "p_alt": p_alt, "mi_nats": mi}
            rows.append({**base, "utility": "log", "gamma": None, "value_at_unit_wealth": mi,
                         "log_wealth_slope": 0.0})
            for gamma in gammas:
                b = gamma / (gamma - 1.0)
                log_a_f = _logsumexp(m["logPO"] + b * (m["logQ"] - m["logPO"]))
                log_a_g = _logsumexp(np.concatenate(
                    [math.log(0.5) + lg + b * (m["logQ"] - lg) for lg in (m["logP0"], m["logP1"])]))
                c = (math.exp((1.0 - gamma) * log_a_g) - math.exp((1.0 - gamma) * log_a_f)) / gamma
                rows.append({**base, "utility": "power", "gamma": gamma, "value_at_unit_wealth": c,
                             "log_wealth_slope": gamma * c})
    return {"config": {"info_levels_nats": list(info_levels), "tree_depths": list(tree_depths),
                       "gammas": list(gammas)}, "rows": rows}


# ── triple identification ────────────────────────────────────────────


def triple_identification(seed: int = SEED, T: int = 50, B: int = 200,
                          p_alts=(0.4, 0.45, 0.5, 0.55, 0.6), gammas=(0.25, 0.5, 1.5)) -> dict:
    """The three role gaps of E_gamma, proportional to E*^{1/(1-gamma)} and normalized under the null."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in p_alts:
        bits = rng.binomial(1, p, size=(B, T)).astype(np.int8)
        log_e_star = np.where(bits == 1, math.log(p / 0.5), math.log((1 - p) / 0.5)).sum(axis=1)
        e_star = np.exp(log_e_star)
        rows.append({"p_alt": p, "utility": "log", "gamma": None, "delta_a": 0.0, "delta_b": 0.0,
                     "delta_c": 0.0})
        for gamma in gammas:
            beta = 1.0 / (1.0 - gamma)
            normalizer = (0.5 * ((p / 0.5) ** beta + ((1 - p) / 0.5) ** beta)) ** T
            if normalizer == 0 or not math.isfinite(normalizer):
                continue
            c = 1.0 / normalizer
            e_gamma = c * e_star ** beta
            log_e_gamma = math.log(c) + beta * log_e_star
            delta_a = float(np.mean(log_e_star)) - float(np.mean(log_e_gamma))
            delta_b = max(0.0, float(np.mean(e_star / e_gamma)) - 1.0)
            delta_c = float(np.mean(log_e_star - log_e_gamma))
            rows.append({"p_alt": p, "utility": "power", "gamma": gamma, "delta_a": delta_a,
                         "delta_b": delta_b, "delta_c": delta_c})
    means = {}
    for key in ("delta_a", "delta_b", "delta_c"):
        means[key] = {f"{g:g}": float(np.mean([r[key] for r in rows if r["utility"] == "power"
                                               and r["gamma"] == g and abs(r["p_alt"] - 0.5) > 1e-9]))
                      for g in gammas}
    return {"config": {"seed": seed, "T": T, "B": B, "p_alts": list(p_alts), "p_null": 0.5,
                       "gammas": list(gammas)},
            "rows": rows, "means_over_alternatives": means}


# ── truncation mismatch ──────────────────────────────────────────────


def truncation_mismatch(T: int = 10, gamma: float = 0.5, sigma: float = 0.2) -> dict:
    """Mismatch_t = ||W^T_t - X*_t||_1 from its closed form, for U_gamma at unit wealth, t = 1..T-1."""
    a = gamma / (gamma - 1.0)
    b = 1.0 / (gamma - 1.0)

    def mom_bin(k: float) -> float:
        return (2.0 / 3.0) * 0.5 ** k + (1.0 / 3.0) * 2.0 ** k

    def mom_cont(k: float) -> float:
        return math.exp(-k * sigma ** 2 / 2.0 + k * k * sigma ** 2 / 2.0)

    def iid(mom) -> list[float]:
        m = mom(a)
        return [float(mom(b) ** t * abs(m ** (T - t) / m ** T - 1.0 / m ** t)) for t in range(1, T)]

    def mixed() -> list[float]:
        def big_a(t: int) -> float:
            return 0.5 * mom_bin(a) ** t + 0.5 * mom_cont(a) ** t
        out = []
        for t in range(1, T):
            out.append(float(sum(0.5 * mom(b) ** t * abs(mom(a) ** (T - t) / big_a(T) - 1.0 / big_a(t))
                                 for mom in (mom_bin, mom_cont))))
        return out

    zero = [0.0] * (T - 1)
    return {"config": {"T": T, "gamma": gamma, "x": 1.0, "binomial_steps": [0.5, 2.0],
                       "binomial_probs": [2 / 3, 1 / 3], "sigma": sigma, "mixture_weight": 0.5},
            "t": list(range(1, T)),
            "binomial": {"log": zero, "power": iid(mom_bin)},
            "continuous": {"log": zero, "power": iid(mom_cont)},
            "mixture": {"log": zero, "power": mixed()}}


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=here / "results" / "rigidity_diagnostics.json")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    out = {
        "growth_rate": growth_rate(args.seed),
        "horizon_stability_gap": horizon_stability_gap(args.seed),
        "value_of_information_sweep": value_of_information_sweep(),
        "triple_identification": triple_identification(args.seed),
        "truncation_mismatch": truncation_mismatch(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
