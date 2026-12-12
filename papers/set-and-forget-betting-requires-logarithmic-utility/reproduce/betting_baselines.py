r"""Betting / e-value baselines adapted from the literature, for a bounded stream.

Every strategy here bets on a [0,1]-bounded stream with null mean ``m`` and
accumulates the capital process

    K_t(m) = prod_{i<=t} (1 + lambda_i (X_i - m)),   lambda_i predictable,

which is a nonnegative martingale with K_0 = 1 under H0: E[X] = m, so Ville's
inequality gives anytime type-I control at level alpha for the rule
``sup_t K_t >= 1/alpha``.

Sources, adapted from the published descriptions (arXiv:2010.09686v6,
Waudby-Smith & Ramdas, *Estimating means of bounded random variables by betting*,
JRSS-B 86(1):1-27, 2024):

  * GRAPA   -- Appendix B.2, eq. (48): lambda_t solves
                 (t-1)^{-1} sum_{i<t} (X_i - m)/(1 + lambda (X_i - m)) = 0,
               truncated to (-c/(1-m), c/m) with c <= 1.  Predictable (uses
               X_1..X_{t-1} only).  Requires root-finding at each t.
  * aGRAPA  -- Appendix B.3: the Taylor approximation (1+y)^{-1} ~ (1-y) of the
               GRAPA stationary condition, giving the closed form
                 lambda_t = -c/(1-m)  \/  (mu_{t-1} - m)/(s2_{t-1} + (mu_{t-1}-m)^2)  /\  c/m,
               with regularized predictable plug-ins after Appendix E.4, eq. (76):
                 mu_t = (1/2 + sum_{i<=t} X_i)/(1 + t),
                 s2_t = (1/20 + sum_{i<=t} (X_i - mu_{i-1})^2)/(1 + t),
               with mu_0 = 1/2.  Eq. (76) centers each square at mu_i.  The
               first bet uses s2_0 = 1/4, where eq. (76) gives 1/20.
  * ONS-m   -- Appendix B.5, Algorithm 1, after Cutkosky & Orabona: online
               Newton step on the exp-concave log-wealth loss, step 2/(2-log 3).
  * Universal portfolio / mixture method -- Cover (1991), Cover & Ordentlich
               (1996): the Dirichlet(1/2,1/2) (Krichevsky-Trofimov) mixture over
               the constant rebalanced portfolio, here mapped onto the truncated
               bet range (-c/(1-m), c/m).  For binary outcomes at c = 1 it equals
               the closed-form KT mixture of the binary horse race; at the default
               c = 0.5 it does not.  The code computes the mixture by quadrature at
               every c.

SIGN CONVENTION FOR ONS (stated because the published pseudocode's ``z_t`` is
written for the ``prod(1 - lambda g)`` wealth convention while we accumulate
``prod(1 + lambda y)``).  We instantiate ONS as gradient descent on the loss
``l_t(lambda) = -log(1 + lambda y_t)`` whose gradient is ``-y_t/(1 + lambda y_t)``;
this is the mathematically correct instantiation of Cutkosky-Orabona for the
wealth we actually accumulate.  ``selftest()`` below checks the convention
empirically.  On its stream the edge E[X] - m is -0.086 and the oracle Kelly
bet is -0.67.  The ONS bet starts at +1 and must move toward that bet.  A sign
error would show at once as divergence to the wrong boundary.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "capital_from_lambdas",
    "lambda_agrapa",
    "lambda_grapa",
    "lambda_ons",
    "oracle_kelly_lambda",
    "oracle_crra_lambda",
    "logcap_constant_lambda",
    "logcap_universal_portfolio",
    "logcap_mixture_laplace",
    "ONS_STEP",
]

ONS_STEP = 2.0 / (2.0 - np.log(3.0))
_EPS = 1e-12


def _bounds(m: float, c: float) -> tuple[float, float]:
    """The valid truncation range (-c/(1-m), c/m) of WSR App. B.2/B.3."""
    return -c / (1.0 - m), c / m


def capital_from_lambdas(X: np.ndarray, m: float, lam: np.ndarray) -> np.ndarray:
    """log K_t for a predictable bet sequence.  lam[i] is used on X[i]."""
    mult = 1.0 + lam * (X - m)
    return np.cumsum(np.log(np.maximum(mult, _EPS)))


# --------------------------------------------------------------------------- #
# aGRAPA (WSR App. B.3, with plug-ins adapted from E.4)                        #
# --------------------------------------------------------------------------- #


def lambda_agrapa(X: np.ndarray, m: float, c: float = 0.5) -> np.ndarray:
    lo, hi = _bounds(m, c)
    T = X.size
    ts = np.arange(1, T + 1)
    csum = np.cumsum(X)
    mu = (0.5 + csum) / (1.0 + ts)                       # mu_t, t = 1..T
    mu_prev = np.concatenate(([0.5], mu[:-1]))           # mu_{i-1} used at step i
    sq = (X - mu_prev) ** 2
    s2 = (1.0 / 20.0 + np.cumsum(sq)) / (1.0 + ts)       # s2_t
    # predictable: the bet at step t uses mu_{t-1}, s2_{t-1}
    mu_lag = np.concatenate(([0.5], mu[:-1]))
    s2_lag = np.concatenate(([0.25], s2[:-1]))
    raw = (mu_lag - m) / (s2_lag + (mu_lag - m) ** 2)
    return np.clip(raw, lo, hi)


# --------------------------------------------------------------------------- #
# GRAPA (WSR App. B.2 eq. 48) -- exact root-finding, predictable               #
# --------------------------------------------------------------------------- #


def _grapa_score(lam: float, y: np.ndarray) -> float:
    return float(np.mean(y / (1.0 + lam * y)))


def lambda_grapa(X: np.ndarray, m: float, c: float = 0.5) -> np.ndarray:
    """Solve eq. (48) at each t with Brent's method (scipy.optimize.brentq).

    The score (t-1)^{-1} sum y_i/(1+lambda y_i) is strictly decreasing in lambda
    (derivative -sum y_i^2/(1+lambda y_i)^2 < 0), so the root is unique and
    bracketed by the truncation bounds; when no sign change exists inside the
    bracket the truncated optimum is the corresponding endpoint.
    """
    lo, hi = _bounds(m, c)
    lo_i, hi_i = lo + 1e-9, hi - 1e-9
    T = X.size
    y = X - m
    out = np.zeros(T)
    for t in range(1, T):                     # bet at index t uses y[:t]
        yp = y[:t]
        if not np.any(yp != 0.0):
            out[t] = 0.0
            continue
        s_lo, s_hi = _grapa_score(lo_i, yp), _grapa_score(hi_i, yp)
        if s_lo <= 0:
            out[t] = lo_i
        elif s_hi >= 0:
            out[t] = hi_i
        else:
            out[t] = brentq(_grapa_score, lo_i, hi_i, args=(yp,), xtol=1e-12)
    return out


# --------------------------------------------------------------------------- #
# ONS-m (WSR App. B.5, Algorithm 1; Cutkosky & Orabona)                        #
# --------------------------------------------------------------------------- #


def lambda_ons(X: np.ndarray, m: float, c: float = 0.5, lam0: float | None = None) -> np.ndarray:
    lo, hi = _bounds(m, c)
    T = X.size
    lam = np.zeros(T)
    cur = float(np.clip(1.0 if lam0 is None else lam0, lo, hi))
    A = 1.0
    for t in range(T):
        lam[t] = cur
        y = float(X[t] - m)
        denom = 1.0 + cur * y
        g = -y / denom if abs(denom) > _EPS else 0.0   # gradient of -log(1+lam*y)
        A += g * g
        cur = float(np.clip(cur - ONS_STEP * g / A, lo, hi))
    return lam


# --------------------------------------------------------------------------- #
# Oracle constant bets: log (Kelly) and CRRA U_gamma(x) = x^gamma / gamma       #
# --------------------------------------------------------------------------- #


def _obj_log(lam: float, y: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * np.log(np.maximum(1.0 + lam * y, _EPS))))


def oracle_kelly_lambda(support: np.ndarray, probs: np.ndarray, m: float,
                        c: float = 0.5) -> float:
    """argmax_lambda E[log(1 + lambda (X - m))] on a finite support (the
    log-optimal / GRO constant bet).  Golden-section on a concave objective."""
    lo, hi = _bounds(m, c)
    y = support - m
    return _golden(lambda L: _obj_log(L, y, probs), lo + 1e-9, hi - 1e-9)


def oracle_crra_lambda(support: np.ndarray, probs: np.ndarray, m: float,
                       gamma: float, c: float = 0.5) -> float:
    """argmax_lambda E[U_gamma(1 + lambda (X - m))], U_gamma(x) = x^gamma/gamma.

    This is the paper's CRRA family U_gamma(x) = x^gamma/gamma, with the log
    recovered at the L'Hopital limit gamma -> 0.  For gamma < 0 and
    gamma in (0,1) the objective is strictly concave in lambda, so the same
    golden-section search applies.
    """
    lo, hi = _bounds(m, c)
    y = support - m

    def obj(L: float) -> float:
        w = np.maximum(1.0 + L * y, _EPS)
        return float(np.sum(probs * (w ** gamma) / gamma))

    return _golden(obj, lo + 1e-9, hi - 1e-9)


def _golden(f, a: float, b: float, tol: float = 1e-12) -> float:
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c1, d1 = b - gr * (b - a), a + gr * (b - a)
    for _ in range(300):
        if f(c1) < f(d1):
            a = c1
        else:
            b = d1
        c1, d1 = b - gr * (b - a), a + gr * (b - a)
        if abs(b - a) < tol:
            break
    return 0.5 * (a + b)


def logcap_constant_lambda(X: np.ndarray, m: float, lam: float) -> np.ndarray:
    return capital_from_lambdas(X, m, np.full(X.size, float(lam)))


# --------------------------------------------------------------------------- #
# Mixture method / Cover universal portfolio                                   #
# --------------------------------------------------------------------------- #


def _mix_logcap(X: np.ndarray, m: float, lam: np.ndarray, w: np.ndarray) -> np.ndarray:
    """log of a discrete mixture of constant-bet capital processes.

    Warning note: on Apple Accelerate the final matmul emits spurious
    divide-by-zero / overflow / underflow RuntimeWarnings when the exponentiated
    matrix carries subnormal entries.  The accumulator is at least the weight of
    the column at each row's maximum and at most the total weight, so it is
    finite and positive by construction.  The warnings are a known BLAS-backend
    false alarm and are suppressed only inside this function.
    """
    inc = np.log(np.maximum(1.0 + np.outer(X - m, lam), _EPS))          # (T, G)
    cum = np.cumsum(inc, axis=0)
    mx = cum.max(axis=1, keepdims=True)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        acc = np.exp(cum - mx) @ w
    return mx[:, 0] + np.log(np.maximum(acc, _EPS))


def logcap_universal_portfolio(X: np.ndarray, m: float, c: float = 0.5,
                               n_grid: int = 601) -> np.ndarray:
    r"""Cover's universal portfolio, restricted to the truncated bet range.

    log K_t = log \int prod_{i<=t}(1 + lambda (X_i - m)) dnu(lambda) with nu the
    Dirichlet(1/2,1/2) (Krichevsky-Trofimov) prior mapped onto the truncated bet
    range.  A mixture of nonnegative martingales is a nonnegative martingale, so
    this is a valid e-process for any prior.  At c = 1 the range is the whole
    one-dimensional bet simplex and nu is Cover-Ordentlich's prior.  At the
    default c = 0.5 the mixture covers only part of the simplex, so its value
    differs from Cover-Ordentlich's universal portfolio.

    The prior is discretized at its own EQUIPROBABLE QUANTILES (Beta(1/2,1/2)
    inverse-cdf at the midpoints of G equal probability bins) with uniform
    weights, rather than by point-sampling the density on a uniform grid.  Point
    sampling puts spurious mass on the endpoints, where the KT density diverges;
    the quantile grid integrates the prior exactly by construction.
    """
    lo, hi = _bounds(m, c)
    from scipy.stats import beta as _beta
    q = (np.arange(n_grid) + 0.5) / n_grid
    lam = lo + (hi - lo) * _beta.ppf(q, 0.5, 0.5)
    lam = np.clip(lam, lo + 1e-9, hi - 1e-9)
    return _mix_logcap(X, m, lam, np.full(n_grid, 1.0 / n_grid))


def logcap_mixture_laplace(X: np.ndarray, m: float, c: float = 0.5,
                           n_grid: int = 601) -> np.ndarray:
    """The same mixture with the uniform (Laplace) prior on the bet range."""
    lo, hi = _bounds(m, c)
    lam = np.linspace(lo + 1e-6, hi - 1e-6, n_grid)
    return _mix_logcap(X, m, lam, np.full(n_grid, 1.0 / n_grid))


# --------------------------------------------------------------------------- #
# Validation: the strategies are run on cases with a known answer or a known    #
# bound, and the results are recorded. No check stops the script; read the      #
# booleans in the output. The constant-bet wrapper is not run, and the CRRA     #
# bet is checked only near gamma = 0.                                           #
# --------------------------------------------------------------------------- #


def selftest(verbose: bool = True) -> dict:
    rng = np.random.default_rng(0)
    m = 0.5
    # paired-difference stream with a real edge, E[X] - m < 0:
    # d in {-1,0,1} mapped to u=(d+1)/2 in {0,0.5,1}
    support = np.array([0.0, 0.5, 1.0])
    pA, pB = 0.39, 0.5619
    pr = np.array([pB * (1 - pA), pA * pB + (1 - pA) * (1 - pB), pA * (1 - pB)])
    pr = pr / pr.sum()
    lam_star = oracle_kelly_lambda(support, pr, m)
    T = 20000
    X = rng.choice(support, size=T, p=pr)

    lam_a = lambda_agrapa(X, m)
    lam_o = lambda_ons(X, m)
    lam_g = lambda_grapa(X[:3000], m)

    checks = {}
    checks["oracle_kelly_lambda"] = lam_star
    checks["agrapa_terminal"] = float(lam_a[-1])
    checks["ons_terminal"] = float(lam_o[-1])
    checks["grapa_terminal"] = float(lam_g[-1])
    # (a) record how far each adaptive bet ends from the oracle Kelly bet (no threshold is applied)
    checks["agrapa_err"] = abs(lam_a[-1] - lam_star)
    checks["ons_err"] = abs(lam_o[-1] - lam_star)
    checks["grapa_err"] = abs(lam_g[-1] - lam_star)
    # (b) sign sanity: with a genuine edge in this direction the oracle bet and
    #     every adaptive bet must share the sign of (E[X] - m)
    edge = float(np.sum(pr * support) - m)
    checks["edge"] = edge
    checks["signs_agree"] = bool(
        np.sign(lam_star) == np.sign(edge)
        and np.sign(lam_a[-1]) == np.sign(edge)
        and np.sign(lam_o[-1]) == np.sign(edge)
        and np.sign(lam_g[-1]) == np.sign(edge)
    )
    # (c) CRRA at gamma -> 0 must recover the Kelly bet (the paper's own limit)
    checks["crra_gamma_1e-6"] = oracle_crra_lambda(support, pr, m, 1e-6)
    checks["crra_limit_err"] = abs(checks["crra_gamma_1e-6"] - lam_star)
    # (d) type-I validity.  The sample mean of K_T is not usable here.  Under
    #     the null these bets shrink toward 0, and log K_t drifts down slowly,
    #     roughly in proportion to log t. So K_T is small on most paths, while
    #     E[K_T] = 1 rests on rare paths.  A few hundred streams
    #     estimate that mean badly.  The check uses the Ville rejection rate.
    #     Its true value is at most alpha.  Its estimate from 600 null streams
    #     has a standard error near 0.009, so the check allows alpha + 0.02.
    alpha = 0.05
    thresh = -np.log(alpha)
    prn = np.array([0.25, 0.5, 0.25])          # pA = pB = 1/2 -> exact null
    Xn = rng.choice(support, size=(600, 1500), p=prn)
    rej = {"agrapa": 0, "ons": 0, "up": 0, "laplace": 0}
    for row in Xn:
        rej["agrapa"] += int((np.maximum.accumulate(
            capital_from_lambdas(row, m, lambda_agrapa(row, m))) >= thresh).any())
        rej["ons"] += int((np.maximum.accumulate(
            capital_from_lambdas(row, m, lambda_ons(row, m))) >= thresh).any())
        rej["up"] += int((np.maximum.accumulate(
            logcap_universal_portfolio(row, m)) >= thresh).any())
        rej["laplace"] += int((np.maximum.accumulate(
            logcap_mixture_laplace(row, m)) >= thresh).any())
    n = Xn.shape[0]
    for k, v in rej.items():
        checks[f"null_rejrate_{k}"] = v / n
    checks["type_I_all_within_alpha_plus_0.02"] = bool(
        all(v / n <= alpha + 0.02 for v in rej.values()))
    # (e) record whether the universal portfolio's log capital is finite at every step of one null stream
    checks["up_finite"] = bool(np.isfinite(logcap_universal_portfolio(Xn[0], m)).all())

    if verbose:
        for k, v in checks.items():
            print(f"  {k:<28} {v}")
    return checks


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Run the betting baselines on cases with known answers and record the results.")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parents[1] / "results" / "betting_baselines_validation.json")
    args = ap.parse_args()
    checks = selftest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
                                    for k, v in checks.items()}, indent=1) + "\n")
    print(f"wrote {args.out}")
