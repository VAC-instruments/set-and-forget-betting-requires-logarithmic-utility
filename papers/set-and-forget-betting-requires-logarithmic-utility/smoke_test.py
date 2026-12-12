"""Smoke test for *Set-and-forget betting requires logarithmic utility*.

Checks the code in ``reproduce/`` against anchors computed here by a different route.
``reproduce/rigidity_diagnostics.py`` writes the stored result the first notebook reads;
``reproduce/betting_baselines.py`` holds the betting strategies of the baseline comparison;
``reproduce/criteo_stream_facts.py`` reads the public Criteo file, and is checked here without it.
No number written by an earlier run is read.

The anchors, each computed here without the code under test:

1. The relative entropy of two Bernoulli laws, summed with ``scipy.special.rel_entr``.
2. ``psi(r) = r I(r)`` for ``U(x) = x^gamma / gamma``, with ``I`` the inverse of ``U'``
   found by root-finding, never by the closed form.
3. The horizon-stability gap of ``U_gamma``: ``psi`` is convex for ``gamma`` in (0, 1) and
   concave for ``gamma < 0``, so Jensen's inequality fixes the sign of the gap.
4. The mutual information of the two-component market, summed over the binomial laws of
   ``scipy.stats.binom``. The value of side information at unit wealth for ``U_gamma``
   approaches it as ``gamma -> 0``, the logarithm's value.
5. The null normalizer of the power-utility e-variable, written out here, gives expectation one
   under the null, by enumerating every sequence of a short horizon. The code's own normalizer
   is not compared with it. At the null rate the code's three gaps vanish.
6. The truncation mismatch of ``U_gamma``: zero when increments are independent, positive on
   the mixture market.
7. The log-optimal constant bet on a two-point law, in closed form, ``lambda = 4p - 2`` at
   centre ``1/2``. The CRRA bet approaches it as ``gamma -> 0``.
8. The plug-in log e-process of the stream facts: the add-one bet multiplies to the Beta(1, 1)
   mixture likelihood ratio, in closed form with ``scipy.special.betaln``. The offset of the
   subsample rule, the treatment-arm row count and the stream's conversion count are checked on
   made-up columns, not a file, against a direct count.

Run from this folder: ``python smoke_test.py`` (numpy and scipy, a few seconds).
Exit 0 and ``SMOKE PASS`` on success; exit 1 and the failed check otherwise.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import betaln, rel_entr
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "reproduce"))

import betting_baselines as bb  # noqa: E402
import criteo_stream_facts as csf  # noqa: E402
import rigidity_diagnostics as rd  # noqa: E402


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    return ok


def inverse_marginal(y: float, gamma: float) -> float:
    """I(y): the wealth x at which U'(x) = x^(gamma - 1) equals y, by root-finding."""
    return brentq(lambda x: x ** (gamma - 1.0) - y, 1e-9, 1e9, xtol=1e-14, rtol=1e-14, maxiter=500)


def main() -> int:
    results = []
    rng = np.random.default_rng(20261102)

    # 1. Bernoulli relative entropy.
    worst = 0.0
    for p, q in rng.uniform(0.02, 0.98, size=(50, 2)):
        direct = float(np.sum(rel_entr([p, 1.0 - p], [q, 1.0 - q])))
        worst = max(worst, abs(rd.kl_bernoulli(p, q) - direct))
    results.append(check("relative entropy", worst < 1e-12, f"max |difference| {worst:.1e} over 50 pairs"))

    # 2. psi(r) = r I(r) for the power utilities.
    worst = 0.0
    for gamma in (-1.0, -0.5, 0.25, 0.5, 0.75, 1.5, 2.0):
        for r in rng.uniform(0.2, 5.0, size=10):
            worst = max(worst, abs(rd.psi_crra(r, gamma) - r * inverse_marginal(r, gamma)) / rd.psi_crra(r, gamma))
    results.append(check("psi = r I(r)", worst < 1e-8, f"max relative difference {worst:.1e}"))

    # 3. The sign of the horizon-stability gap, and a nonzero mean gap away from the logarithm.
    signs_ok = True
    for gamma, sign in ((0.25, -1.0), (0.5, -1.0), (0.75, -1.0), (-1.0, 1.0), (-0.5, 1.0)):
        u, v = rng.uniform(0.5, 2.0, size=(2, 200))
        lam = rng.uniform(0.1, 0.9, size=200)
        r = lam * u + (1 - lam) * v
        gap = (np.array([rd.psi_crra(x, gamma) for x in r]) - lam * np.array([rd.psi_crra(x, gamma) for x in u])
               - (1 - lam) * np.array([rd.psi_crra(x, gamma) for x in v]))
        signs_ok &= bool(np.all(sign * gap >= -1e-12))
    mean_gap = float(np.mean(rd.abs_gap_draws(0.5, seed=7, n_tuples=512)))
    results.append(check("horizon-stability gap", signs_ok and mean_gap > 1e-3,
                         f"Jensen signs {'hold' if signs_ok else 'fail'}; mean |gap| at gamma = 0.5 is {mean_gap:.4f}"))

    # 4. Mutual information of the two-component market, and the logarithm as the gamma -> 0 limit.
    t_depth, target = 8, 0.05
    p_alt = rd._p_alt_for_mi(t_depth, target)
    k = np.arange(t_depth + 1)
    p0, p1 = binom.pmf(k, t_depth, 0.5), binom.pmf(k, t_depth, p_alt)
    mix = 0.5 * (p0 + p1)
    mi_direct = 0.5 * float(np.sum(rel_entr(p0, mix))) + 0.5 * float(np.sum(rel_entr(p1, mix)))
    small = []
    for gamma in (1e-3, 1e-4):
        sweep = rd.value_of_information_sweep(info_levels=(target,), tree_depths=(t_depth,), gammas=(gamma,))
        log_row, power_row = sweep["rows"]
        small.append(abs(power_row["value_at_unit_wealth"] - mi_direct) / mi_direct / gamma)
        mi_code = log_row["value_at_unit_wealth"]
    results.append(check("value of information", abs(mi_code - mi_direct) < 1e-12 and abs(mi_direct - target) < 1e-9
                         and max(small) < 2.0,
                         f"I = {mi_direct:.12f} nats; power value within {max(small):.2f} gamma of it"))

    # 5. Triple identification: null normalization by enumeration, and zero gaps at the null rate.
    t_short, p, gamma = 10, 0.6, 0.5
    beta = 1.0 / (1.0 - gamma)
    normalizer = (0.5 * ((p / 0.5) ** beta + ((1 - p) / 0.5) ** beta)) ** t_short
    total = 0.0
    for seq in itertools.product((0, 1), repeat=t_short):
        ones = sum(seq)
        e_star = (p / 0.5) ** ones * ((1 - p) / 0.5) ** (t_short - ones)
        total += 0.5 ** t_short * e_star ** beta / normalizer
    out = rd.triple_identification(seed=3, T=t_short, B=100, p_alts=(0.5, p), gammas=(gamma, 1.5))
    at_null = [r for r in out["rows"] if r["utility"] == "power" and abs(r["p_alt"] - 0.5) < 1e-12]
    zero_at_null = all(abs(r[key]) < 1e-12 for r in at_null for key in ("delta_a", "delta_b", "delta_c"))
    a_equals_c = all(abs(r["delta_a"] - r["delta_c"]) < 1e-9 for r in out["rows"])
    results.append(check("triple identification", abs(total - 1.0) < 1e-12 and zero_at_null and a_equals_c,
                         f"null expectation {total:.15f}; gaps zero at the null rate: {zero_at_null}; delta_a = delta_c: {a_equals_c}"))

    # 6. Truncation mismatch.
    tm = rd.truncation_mismatch(T=10, gamma=0.5)
    independent_zero = max(max(tm["binomial"]["power"]), max(tm["continuous"]["power"])) < 1e-12
    results.append(check("truncation mismatch", independent_zero and min(tm["mixture"]["power"]) > 0,
                         f"zero on independent increments: {independent_zero}; mixture max {max(tm['mixture']['power']):.4f}"))

    # 7. The log-optimal constant bet, and the CRRA bet as gamma -> 0.
    support = np.array([0.0, 1.0])
    worst_kelly = worst_crra = 0.0
    for q in (0.3, 0.45, 0.6, 0.7):
        probs = np.array([1.0 - q, q])
        lam = bb.oracle_kelly_lambda(support, probs, 0.5)
        worst_kelly = max(worst_kelly, abs(lam - (4 * q - 2)))
        worst_crra = max(worst_crra, abs(bb.oracle_crra_lambda(support, probs, 0.5, gamma=1e-6) - lam))
    x = rng.choice(support, size=500)
    direct = np.cumsum(np.log1p(0.3 * (x - 0.5)))
    worst_cap = float(np.max(np.abs(bb.logcap_constant_lambda(x, 0.5, 0.3) - direct)))
    results.append(check("log-optimal bet", worst_kelly < 1e-6 and worst_crra < 1e-4 and worst_cap < 1e-10,
                         f"|lambda - (4p - 2)| <= {worst_kelly:.1e}; CRRA limit within {worst_crra:.1e}"))

    # 8. The plug-in log e-process against the mixture likelihood ratio, and the stream facts on made-up columns.
    stream = (rng.random(5000) < 0.01).astype(np.uint8)
    null = 0.004
    ones = np.cumsum(stream)
    steps = np.arange(1, stream.size + 1)
    mixture = betaln(ones + 1.0, steps - ones + 1.0) - ones * np.log(null) - (steps - ones) * np.log1p(-null)
    worst_e = float(np.max(np.abs(csf.plugin_log_e(stream, null) - mixture)))
    n_rows = 80_000
    arm = (rng.random(n_rows) < 0.8).astype(np.uint8)
    converted = (rng.random(n_rows) < np.where(arm == 1, 0.2, 0.02)).astype(np.uint8)
    out = csf.facts({"treatment": arm, "conversion": converted, "visit": converted})
    picked = np.arange(1, n_rows + 1) % csf.STRIDE == 0
    in_arm = converted[picked & (arm == 1)]
    counts_ok = (out["subsample"]["rows"] == int(picked.sum()) and out["subsample"]["last_row_of_file"] == n_rows
                 and out["subsample"]["treatment_rows"] == in_arm.size
                 and out["stream"]["conversions"] == int(in_arm.sum()))
    results.append(check("stream facts", worst_e < 1e-8 and counts_ok,
                         f"max |log e - mixture| {worst_e:.1e}; subsample counts agree with a direct count: {counts_ok}"))

    ok = all(results)
    print("SMOKE PASS" if ok else "SMOKE FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
