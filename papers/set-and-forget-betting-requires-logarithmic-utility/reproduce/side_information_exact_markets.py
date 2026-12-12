"""The value of side information on exactly solvable markets: the wealth-independence converse.

Writes ``side_information_exact_markets.json`` and ``side_information_exact_markets_cells.jsonl``,
the stored results ``side_information_exact_markets.json`` and
``side_information_exact_markets_cells.json`` in ``results/`` (the second holds the same rows under
a ``cells`` key).

The paper's converse theorem: let ``U`` be C^1, strictly increasing and strictly concave with the
Inada conditions, with ``psi(r) = r I(r)`` of one-signed curvature, and let the signal ``G`` take
finitely many values, each with probability strictly between 0 and 1, and carry information about
the market, ``I(F_T; G) > 0``. If the value of side information
``V_T(x;U) = u_T^G(x;U) - u_T^F(x;U)`` does not depend on the starting value ``x``, then
``U = a log x + b``. A signal independent of the market has ``V_T = 0`` for every ``U``, as on the
``trivial_*`` markets.

The proof's mechanism is the dual-parameter collapse: the envelope theorem turns
wealth-independence into ``y_T^G(x) = y_T(x)``; the two budget identities turn that into
``E[psi(y Z_T)] = E[psi(y Z_T R_G)]`` for every ``y > 0``; one-signed curvature of ``psi``
promotes that to a conditional Jensen equality, which forces ``psi`` affine.

Everything below is an exact finite sum or a one-dimensional root-find, except on the Gaussian
market (``gaussian_market``), where adaptive quadrature gives the values. Nothing is sampled, so
there are no confidence intervals: every reported number is exact up to float64 rounding, and the
rounding floor is reported beside it. The checks P0 to P10 and their tolerances (``TOL_*``) were
fixed before the run; ``verdicts`` records each.

The two eight-point markets whose side information has D(nu) = 0 are built from the cell
probabilities in ``PINNED_ROOTS``, and each is checked for D(nu) = 0 and its mutual information.
``--search-roots`` searches for markets with D(nu) = 0 afresh. The solution set is not unique when
K > 2, so a search can return other cell probabilities; the default fixes the two markets the
reported figures use.

Run from this folder's parent::

    python reproduce/side_information_exact_markets.py --out-dir <dir>                  # the stored run
    python reproduce/side_information_exact_markets.py --out-dir <dir> --search-roots   # search the roots
    python reproduce/side_information_exact_markets.py --out-dir <dir> --smoke          # a reduced grid

It needs numpy and scipy.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from eprocess_common import write_cells
from scipy import integrate, optimize, special

NAME = "side_information_exact_markets"

X_GRID = np.array([1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 1e3, 1e4])
EPS64 = float(np.finfo(float).eps)

# The tolerances of the checks, fixed before the run.
TOL_P0 = 1e-7
TOL_P0_MISS = 1e-3
TOL_P0_FORM_DIFF = 1e-4
TOL_P1_RHO = 1e-12
TOL_P1_RV = 1e-10
TOL_P1_MI = 1e-10
TOL_P2_RV = 1e-3
TOL_P2_RHO_CONST = 1e-12
TOL_P2_SLOPE = 1e-9
TOL_P4B_D = 1e-13
TOL_P4B_RV = 1e-10
TOL_P5 = 1e-12
TOL_P7_CLOSED = 1e-12
TOL_P7_BUDGET = 1e-13
TOL_P10 = 1e-11


# --------------------------------------------------------------------------------------
# Utilities.  Every function takes u = log r, which keeps extreme kernels finite.
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Utility:
    uid: str
    family: str  # log | crra | mix | sine
    params: tuple[float, ...]
    curvature: int  # +1 psi convex, -1 psi concave, 0 psi affine, 2 psi changes sign
    in_class: bool  # strictly concave + Inada (+ one-signed psi curvature for the theorem)

    def log_psi(self, u: np.ndarray) -> np.ndarray:
        if self.family == "log":
            return np.zeros_like(u)
        if self.family == "crra":
            (g,) = self.params
            return (g / (g - 1.0)) * u
        if self.family == "mix":
            a1, a2 = self.params
            return np.logaddexp((1.0 - a1) * u, (1.0 - a2) * u) - math.log(2.0)
        eps, nu = self.params
        return np.log1p(eps * np.sin(nu * u))

    def psi(self, u: np.ndarray) -> np.ndarray:
        return np.exp(self.log_psi(u))

    def log_I(self, u: np.ndarray) -> np.ndarray:
        return self.log_psi(u) - u

    def phi(self, u: np.ndarray) -> np.ndarray:
        """U(I(r)) at r = e^u, up to one additive constant per utility.

        Phi(r) = r I(r) - int_1^r I(s) ds, so Phi'(r) = r I'(r) = d/dr U(I(r)). For log and
        CRRA the constant is chosen so Phi equals U(I(r)) exactly (U = log w, U = w^g/g),
        which the direct-optimization route P0 needs.
        """
        if self.family == "log":
            return -u
        if self.family == "crra":
            (g,) = self.params
            return np.exp((g / (g - 1.0)) * u) / g
        if self.family == "mix":
            a1, a2 = self.params
            out = np.zeros_like(u)
            for a in (a1, a2):
                out += 0.5 * (np.exp((1.0 - a) * u) * (-a / (1.0 - a)) + 1.0 / (1.0 - a))
            return out
        eps, nu = self.params
        return (1.0 + eps * np.sin(nu * u)) - u - (eps / nu) * (1.0 - np.cos(nu * u))

    def U(self, w: np.ndarray) -> np.ndarray:
        if self.family == "log":
            return np.log(w)
        if self.family == "crra":
            (g,) = self.params
            return w**g / g
        msg = f"closed-form U only for log/crra, not {self.family}"
        raise ValueError(msg)

    def Uprime(self, w: np.ndarray) -> np.ndarray:
        if self.family == "log":
            return 1.0 / w
        if self.family == "crra":
            (g,) = self.params
            return w ** (g - 1.0)
        msg = f"closed-form U' only for log/crra, not {self.family}"
        raise ValueError(msg)

    def closed_form_s(self, log_x: float, logw: np.ndarray, logz: np.ndarray) -> float | None:
        """log y from the closed-form budget identity, or None if there is none."""
        if self.family == "log":
            return -log_x + float(special.logsumexp(logw))
        if self.family == "crra":
            (g,) = self.params
            b = g / (g - 1.0)
            log_a = float(special.logsumexp(logw + b * logz))
            return (g - 1.0) * (log_x - log_a)
        return None


def make_utilities(sine_eps: tuple[float, ...], nu: float = 1.0) -> list[Utility]:
    out = [Utility("log", "log", (), 0, True)]
    for g in (-1.0, 0.25, 0.5, 0.75):
        out.append(Utility(f"crra_{g:g}", "crra", (g,), +1 if 0.0 < g < 1.0 else -1, True))
    out.append(Utility("mix_1.5_3", "mix", (1.5, 3.0), +1, True))
    out.append(Utility("mix_0.4_0.8", "mix", (0.4, 0.8), -1, True))
    for eps in sine_eps:
        concave = eps * math.sqrt(1.0 + nu * nu) < 1.0
        out.append(Utility(f"sine_{eps:g}_nu{nu:g}", "sine", (eps, nu), 2, concave))
    return out


def selftest_utilities(utils: list[Utility]) -> dict[str, Any]:
    """Phi'(r) = r I'(r), I strictly decreasing, and the stated curvature of psi."""
    u = np.linspace(-6.0, 6.0, 2001)
    h = 1e-5
    rows = {}
    for ut in utils:
        dphi_du = (ut.phi(u + h) - ut.phi(u - h)) / (2 * h)
        di_du = (np.exp(ut.log_I(u + h)) - np.exp(ut.log_I(u - h))) / (2 * h)
        target = np.exp(u) * di_du  # d/du Phi = r * (r I'(r)) = r * dI/du
        scale = np.maximum(np.abs(target), 1.0)
        err = float(np.max(np.abs(dphi_du - target) / scale))
        decreasing = bool(np.all(di_du < 0))
        # psi'' sign on r: psi'' = d/dr(d psi/dr); use u-derivatives
        psi = ut.psi(u)
        dpsi = np.gradient(psi, u)
        d2psi = np.gradient(dpsi, u)
        psi_rr = (d2psi - dpsi) * np.exp(-2 * u)  # psi''(r) = (psi_uu - psi_u)/r^2
        inner = slice(5, -5)
        # curvature is counted only where it exceeds 1e-6 of its natural scale psi(r)/r^2, so
        # the finite-difference noise of an affine psi (log) is not read as curvature
        scale = 1e-6 * psi * np.exp(-2 * u)
        pos = int(np.sum(psi_rr[inner] > scale[inner]))
        neg = int(np.sum(psi_rr[inner] < -scale[inner]))
        rows[ut.uid] = {
            "phi_prime_equals_rIprime_max_rel_err": err,
            "I_strictly_decreasing_on_grid": decreasing,
            "psi_curvature_pos_points": pos,
            "psi_curvature_neg_points": neg,
            "declared_curvature": ut.curvature,
            "declared_in_class": ut.in_class,
        }
    return rows


# --------------------------------------------------------------------------------------
# Markets.  Atoms carry P, Z_T = dQ/dP on F_T, and the conditional law of G given F_T.
# --------------------------------------------------------------------------------------


@dataclass
class Market:
    mid: str
    kind: str
    P: np.ndarray
    logZ: np.ndarray
    p: np.ndarray  # shape (n_atoms, n_g): P(G = g | atom)
    meta: dict = field(default_factory=dict)

    @property
    def pi(self) -> np.ndarray:
        return self.P @ self.p

    @property
    def Pbar(self) -> np.ndarray:
        return self.P[:, None] * self.p

    @property
    def logZG(self) -> np.ndarray:
        """log of Z_T * pi_g / P(G=g|F_T): the density of Q (x) P_G against the joint law."""
        return self.logZ[:, None] + np.log(self.pi)[None, :] - np.log(np.maximum(self.p, 1e-300))

    @property
    def mi(self) -> float:
        pb = self.Pbar
        terms = special.xlogy(pb, self.p) - pb * np.log(self.pi)[None, :]
        return math.fsum(terms.ravel())


def _entropy_bern(p: np.ndarray) -> np.ndarray:
    return -(special.xlogy(p, p) + special.xlogy(1.0 - p, 1.0 - p))


def f_market(T: int, p_alt: float, mid: str | None = None) -> Market:
    """The value-of-information market of the body diagnostics (``rigidity_diagnostics.py``), exact over k."""
    k = np.arange(T + 1)
    logC = special.gammaln(T + 1) - special.gammaln(k + 1) - special.gammaln(T - k + 1)
    logP0 = logC + k * math.log(0.5) + (T - k) * math.log(0.5)
    logP1 = logC + k * math.log(p_alt) + (T - k) * math.log1p(-p_alt)
    logQ = logC - T * math.log(2.0)
    logPO = np.logaddexp(logP0, logP1) + math.log(0.5)
    P = np.exp(logPO)
    p1 = np.exp(math.log(0.5) + logP1 - logPO)
    p = np.column_stack([1.0 - p1, p1])
    mk = Market(
        mid or f"F_T{T}_palt{p_alt:.6f}",
        "F",
        P,
        logQ - logPO,
        p,
        {"T": T, "p_alt": p_alt, "b": 2, "richness_SM1_proxy": "binomial (SM1 fails)"},
    )
    return mk


def f_market_for_mi(T: int, target: float) -> Market:
    def gap(pa: float) -> float:
        return f_market(T, pa).mi - target

    # upper end 0.99, not 1 - 1e-12: at T = 32 a bracket end that close to 1 underflows
    # P(G=1 | k) to exactly 0 and turns the mutual information into 0 * log 0 = NaN
    hi = 0.99
    while gap(hi) <= 0.0 and hi < 1.0 - 1e-9:
        hi = 1.0 - 0.1 * (1.0 - hi)
    pa = optimize.brentq(gap, 0.5 + 1e-12, hi, xtol=1e-15, rtol=4 * EPS64)
    mk = f_market(T, pa, mid=f"F_T{T}_MI{target:g}")
    mk.meta.update({"target_mi": target})
    return mk


def m_lattice(b: int, T: int, span: float = 0.3) -> tuple[np.ndarray, np.ndarray, dict]:
    """i.i.d. b-point steps, P uniform, Q an exponential tilt on an integer lattice.

    One-step log-ratios log xi_j = delta*m_j - c with m_j the odd integers in
    [-(b-1), b-1] and delta = span/(b-1), so every b shares the same xi span. log Z_T depends
    on the path only through M = sum of the m's, so the atoms are the lattice values of M.
    """
    m = np.arange(-(b - 1), b, 2, dtype=float)
    delta = span / (b - 1)
    c = float(special.logsumexp(delta * m) - math.log(b))
    step = np.full(b, 1.0 / b)
    # exact convolution on the integer lattice (offset so indices are non-negative)
    pmf = np.array([1.0])
    for _ in range(T):
        new = np.zeros(len(pmf) + 2 * (b - 1))
        for j in range(b):
            new[2 * j : 2 * j + len(pmf)] += step[j] * pmf
        pmf = new
    M_vals = np.arange(-T * (b - 1), T * (b - 1) + 1, dtype=float)
    keep = pmf > 0
    # only every other lattice point is reachable (parity of T*(b-1)); drop empty atoms
    pmf_full = np.zeros(len(M_vals))
    pmf_full[: len(pmf)] = pmf
    # map: index i <-> M = -T(b-1) + i ; the convolution above steps by 2 per unit of m
    # rebuild directly to be safe
    M_support = []
    P_support = []
    for i, prob in enumerate(pmf):
        if prob > 0:
            M_support.append(-T * (b - 1) + i)
            P_support.append(prob)
    M_arr = np.array(M_support, dtype=float)
    P_arr = np.array(P_support)
    logZ = delta * M_arr - T * c
    xi = np.exp(delta * m - c)
    # range of Z_{T-1} for the (SM2) proxy
    zt1 = np.exp(delta * np.arange(-(T - 1) * (b - 1), (T - 1) * (b - 1) + 1, 2) - (T - 1) * c)
    meta = {
        "b": b,
        "T": T,
        "delta": delta,
        "c": c,
        "xi_min": float(xi.min()),
        "xi_max": float(xi.max()),
        "xi_support_size": b,
        "one_interior": bool(xi.min() < 1.0 < xi.max()),
        "Z_Tm1_min": float(zt1.min()),
        "Z_Tm1_max": float(zt1.max()),
        "n_atoms": len(P_arr),
        "richness_SM1_proxy": "binomial (SM1 fails)" if b == 2 else f"{b}-point step law",
    }
    del keep, pmf_full, M_vals
    return P_arr, logZ, meta


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cw = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cw, 0.5)])


def m_market_for_mi(b: int, T: int, target: float) -> Market | None:
    P, logZ, meta = m_lattice(b, T)
    med = _weighted_median(logZ, P)

    def build(kappa: float) -> Market:
        p1 = special.expit(kappa * (logZ - med))
        p1 = np.clip(p1, 1e-300, 1.0 - 1e-16)
        return Market(f"M_b{b}_T{T}_MI{target:g}", "M", P, logZ, np.column_stack([1.0 - p1, p1]), dict(meta))

    kmax = 1e4
    if build(kmax).mi < target:
        return None
    kappa = optimize.brentq(lambda k: build(k).mi - target, 1e-9, kmax, xtol=1e-14, rtol=4 * EPS64)
    mk = build(kappa)
    mk.meta.update({"kappa": kappa, "target_mi": target, "median_logZ": med})
    return mk


def trivial_market(base: Market, mid: str) -> Market:
    n = len(base.P)
    p = np.full((n, 2), 0.5)
    mk = Market(mid, "trivial", base.P.copy(), base.logZ.copy(), p, dict(base.meta))
    mk.meta["trivial_G"] = True
    return mk


# --------------------------------------------------------------------------------------
# Dual parameters and value functions.
# --------------------------------------------------------------------------------------


def solve_s(log_x: float, logw: np.ndarray, logz: np.ndarray, ut: Utility) -> tuple[float, float]:
    """s = log y solving E_w[Z I(yZ)] = x, i.e. log E_w[psi(yZ)] - s = log x.

    Returns (s, relative budget residual). F is strictly decreasing in s because the budget
    E[Z I(yZ)] is strictly decreasing in y.
    """

    def F(s: float) -> float:
        return float(special.logsumexp(logw + ut.log_psi(s + logz))) - s - log_x

    s0 = -log_x
    lo, hi = s0 - 1.0, s0 + 1.0
    for _ in range(200):
        if F(lo) > 0:
            break
        lo -= 2.0 * (s0 - lo + 1.0)
    for _ in range(200):
        if F(hi) < 0:
            break
        hi += 2.0 * (hi - s0 + 1.0)
    s = optimize.brentq(F, lo, hi, xtol=1e-15, rtol=4 * EPS64, maxiter=1000)
    budget = math.exp(float(special.logsumexp(logw + ut.log_psi(s + logz))) - s)
    return s, abs(budget - math.exp(log_x)) / math.exp(log_x)


def fexp(w: np.ndarray, vals: np.ndarray) -> float:
    return math.fsum((w * vals).ravel())


def constant_fit_residual(V: np.ndarray) -> float:
    m = float(np.mean(V))
    if m == 0.0:
        return float("inf") if np.any(V != 0) else 0.0
    return float(np.sqrt(np.mean((V - m) ** 2)) / abs(m))


def loglog_slope(xs: np.ndarray, V: np.ndarray) -> float | None:
    if np.any(V == 0) or not (np.all(V > 0) or np.all(V < 0)):
        return None
    A = np.column_stack([np.log(xs), np.ones_like(xs)])
    coef, *_ = np.linalg.lstsq(A, np.log(np.abs(V)), rcond=None)
    return float(coef[0])


def run_market_utility(mk: Market, ut: Utility, xs: np.ndarray = X_GRID) -> dict[str, Any]:
    t0 = time.perf_counter()
    P = mk.P
    logP = np.log(P)
    Pbar = mk.Pbar
    logZG = mk.logZG
    pi = mk.pi
    logPbar_flat = np.log(Pbar).ravel()
    logZG_flat = logZG.ravel()
    ng = mk.p.shape[1]

    out: dict[str, list] = {k: [] for k in (
        "sF", "sD", "sS", "uF", "uD", "uS", "VD", "VS", "rho",
        "budget_res", "closed_form_rel_err", "p10_res",
    )}
    for x in xs:
        lx = math.log(x)
        sF, rF = solve_s(lx, logP, mk.logZ, ut)
        sD, rD = solve_s(lx, logPbar_flat, logZG_flat, ut)
        sS, rS = [], []
        for g in range(ng):
            lw = np.log(Pbar[:, g]) - math.log(pi[g])
            sg, rg = solve_s(lx, lw, logZG[:, g], ut)
            sS.append(sg)
            rS.append(rg)
        uF = fexp(P, ut.phi(sF + mk.logZ))
        uD = fexp(Pbar.ravel(), ut.phi(sD + logZG_flat))
        uS = math.fsum(fexp(Pbar[:, g], ut.phi(sS[g] + logZG[:, g])) for g in range(ng))
        # closed-form cross-check (P7)
        cf = []
        for s_num, lw, lz in ((sF, logP, mk.logZ), (sD, logPbar_flat, logZG_flat)):
            s_cf = ut.closed_form_s(lx, lw, lz)
            if s_cf is not None:
                cf.append(abs(math.expm1(s_num - s_cf)))
        # P10: u - x y - E[J(yZ)] with J = Phi - psi (equals the budget residual times x y)
        EJ = fexp(P, ut.phi(sF + mk.logZ) - ut.psi(sF + mk.logZ))
        p10 = abs(uF - x * math.exp(sF) - EJ) / max(abs(uF), abs(x * math.exp(sF)), 1.0)
        out["sF"].append(sF)
        out["sD"].append(sD)
        out["sS"].append(sS)
        out["uF"].append(uF)
        out["uD"].append(uD)
        out["uS"].append(uS)
        out["VD"].append(uD - uF)
        out["VS"].append(uS - uF)
        out["rho"].append(math.exp(sD - sF))
        out["budget_res"].append(max([rF, rD, *rS]))
        out["closed_form_rel_err"].append(max(cf) if cf else None)
        out["p10_res"].append(p10)

    VD = np.array(out["VD"])
    VS = np.array(out["VS"])
    rho = np.array(out["rho"])
    uF = np.array(out["uF"])
    res = {
        "market": mk.mid,
        "utility": ut.uid,
        "family": ut.family,
        "in_class": ut.in_class,
        "curvature": ut.curvature,
        "mi": mk.mi,
        "x": xs.tolist(),
        "V_decoupled": VD.tolist(),
        "V_per_g": VS.tolist(),
        "rho": rho.tolist(),
        "u_F": uF.tolist(),
        "rV_decoupled": constant_fit_residual(VD),
        "rV_per_g": constant_fit_residual(VS),
        "rho_minus_1_max_abs": float(np.max(np.abs(rho - 1.0))),
        "rho_const_rel_spread": float(np.max(np.abs(rho / np.mean(rho) - 1.0))),
        "slope_decoupled": loglog_slope(xs, VD),
        "slope_per_g": loglog_slope(xs, VS),
        "max_budget_residual": float(np.max(out["budget_res"])),
        "max_closed_form_rel_err": (
            float(max(v for v in out["closed_form_rel_err"] if v is not None))
            if any(v is not None for v in out["closed_form_rel_err"]) else None
        ),
        "max_p10_residual": float(np.max(out["p10_res"])),
        "VD_minus_VS_min": float(np.min(VD - VS)),
        "abs_V_max": float(max(np.max(np.abs(VD)), np.max(np.abs(VS)))),
        "abs_uF_max": float(np.max(np.abs(uF))),
        "nu": ut.params[1] if ut.family == "sine" else None,
        "eps": ut.params[0] if ut.family == "sine" else None,
        "wall_s": time.perf_counter() - t0,
    }
    if ut.family == "crra":
        (g,) = ut.params
        b = g / (g - 1.0)
        A_F = math.exp(float(special.logsumexp(logP + b * mk.logZ)))
        A_G = math.exp(float(special.logsumexp(logPbar_flat + b * logZG_flat)))
        c_dec = (A_G ** (1.0 - g) - A_F ** (1.0 - g)) / g
        B = [
            math.exp(float(special.logsumexp(np.log(Pbar[:, gg]) - math.log(pi[gg]) + b * logZG[:, gg])))
            for gg in range(ng)
        ]
        c_perg = (sum(pi[gg] * B[gg] ** (1.0 - g) for gg in range(ng)) - A_F ** (1.0 - g)) / g
        # Minkowski form: pi_g B_g^{1/k} = || p_g / Z ||_{k,Q},  B_F^{1/k} = || 1/Z ||_{k,Q}
        k = 1.0 / (1.0 - g)
        logQ = logP + mk.logZ
        norms = [
            math.exp(float(special.logsumexp(logQ + k * (np.log(mk.p[:, gg]) - mk.logZ))) / k)
            for gg in range(ng)
        ]
        norm_F = math.exp(float(special.logsumexp(logQ - k * mk.logZ)) / k)
        mink_lhs = [pi[gg] * B[gg] ** (1.0 / k) for gg in range(ng)]
        res.update({
            "c_decoupled_closed": c_dec,
            "c_per_g_closed": c_perg,
            "c_decoupled_fit_rel_err": float(np.max(np.abs(VD / (c_dec * xs**g) - 1.0))) if c_dec else None,
            "c_per_g_fit_rel_err": float(np.max(np.abs(VS / (c_perg * xs**g) - 1.0))) if c_perg else None,
            "minkowski_identity_max_rel_err": float(max(
                abs(a / bnorm - 1.0) for a, bnorm in zip(mink_lhs, norms, strict=True)
            )),
            "minkowski_sum_norms_minus_norm_F": float(sum(norms) - norm_F),
            "rho_closed": (A_F / A_G) ** (g - 1.0),
        })
    return res


# --------------------------------------------------------------------------------------
# P3 / P4a: the conditional Jensen gap and the unconditional psi-gap.
# --------------------------------------------------------------------------------------


def jensen_gap_signs(mk: Market, ut: Utility, log_y: np.ndarray) -> dict[str, Any]:
    logZG = mk.logZG
    pos = neg = zero = 0
    for ly in log_y:
        base = ut.psi(ly + mk.logZ)
        cond = np.sum(mk.p * ut.psi(ly + logZG), axis=1)
        gam = cond - base
        scale = np.maximum(base, 1e-300)
        rel = gam / scale
        thr = 1e-12
        pos += int(np.sum(rel > thr))
        neg += int(np.sum(rel < -thr))
        zero += int(np.sum(np.abs(rel) <= thr))
    counted = pos + neg
    if ut.curvature == +1:
        frac = pos / counted if counted else None
    elif ut.curvature == -1:
        frac = neg / counted if counted else None
    else:
        frac = None
    return {"pos": pos, "neg": neg, "below_1e-12": zero, "predicted_sign_fraction": frac}


def char_gap(mk: Market, nu: float) -> complex:
    """D(nu) = E_joint[exp(i nu log Z^G)] - E_P[exp(i nu log Z_T)] (exact sum)."""
    zb = mk.Pbar * np.exp(1j * nu * mk.logZG)
    zf = mk.P * np.exp(1j * nu * mk.logZ)
    re = math.fsum(zb.real.ravel()) - math.fsum(zf.real)
    im = math.fsum(zb.imag.ravel()) - math.fsum(zf.imag)
    return complex(re, im)


def psi_gap_profile(mk: Market, ut: Utility, log_y: np.ndarray) -> dict[str, Any]:
    eps, nu = ut.params
    D = char_gap(mk, nu)
    pb = mk.Pbar.ravel()
    lzg = mk.logZG.ravel()
    gaps = np.array([fexp(pb, ut.psi(ly + lzg)) - fexp(mk.P, ut.psi(ly + mk.logZ)) for ly in log_y])
    fourier = eps * np.imag(np.exp(1j * nu * log_y) * D)
    sign_changes = int(np.sum(np.sign(gaps[1:]) * np.sign(gaps[:-1]) < 0))
    zeros = []
    for i in range(len(log_y) - 1):
        if gaps[i] == 0 or gaps[i] * gaps[i + 1] < 0:

            def gfun(ly: float) -> float:
                return fexp(pb, ut.psi(ly + lzg)) - fexp(mk.P, ut.psi(ly + mk.logZ))

            if gaps[i] == 0:
                zeros.append((float(log_y[i]), 0.0))
                continue
            z = optimize.brentq(gfun, log_y[i], log_y[i + 1], xtol=1e-15, rtol=4 * EPS64)
            zeros.append((z, abs(gfun(z))))
    return {
        "D_abs": abs(D),
        "D": [D.real, D.imag],
        "gap_max_abs": float(np.max(np.abs(gaps))),
        "fourier_form_max_abs_err": float(np.max(np.abs(gaps - fourier))),
        "sign_changes": sign_changes,
        "n_zeros": len(zeros),
        "max_abs_gap_at_zero": float(max((z[1] for z in zeros), default=float("nan"))),
    }


# --------------------------------------------------------------------------------------
# P4b: build a G with D(nu) = 0 on a K-cell partition of log Z_T.
# --------------------------------------------------------------------------------------

# The two markets with D(nu) = 0 on the eight-point lattice market at T = 16: the cell
# probabilities q at full precision, and the number of atoms in each cell in increasing order
# of log Z_T. The solution set is not unique when K > 2, so the default fixes the two markets
# the reported figures use; --search-roots runs search_d_zero afresh, which can find other roots.
PINNED_ROOTS: tuple[dict[str, Any], ...] = (
    {"nu": 1.0, "K": 6, "target_mi": 0.05, "cell_sizes": [48, 5, 3, 4, 5, 48],
     "q": [0.3590151739445361, 0.1408771002790714, 0.14325506574263586, 0.1510506643573474,
           0.13489722972707283, 0.0030037100789971757]},
    {"nu": 2.0, "K": 3, "target_mi": 0.05, "cell_sizes": [53, 7, 53],
     "q": [0.23377610674598498, 0.01208862947080426, 0.05767329852592033]},
)


def _cells(P: np.ndarray, logZ: np.ndarray, K: int) -> np.ndarray:
    """K contiguous cells of log Z_T with roughly equal P-mass."""
    order = np.argsort(logZ)
    cw = np.cumsum(P[order])
    cell_sorted = np.minimum((cw - 0.5 * P[order]) * K, K - 1e-9).astype(int)
    cell = np.empty_like(cell_sorted)
    cell[order] = cell_sorted
    return cell


def cell_market(
    P: np.ndarray, logZ: np.ndarray, K: int, q: np.ndarray, meta: dict, mid: str,
    cell: np.ndarray | None = None,
) -> Market:
    if cell is None:
        cell = _cells(P, logZ, K)
    p1 = q[cell]
    mk = Market(mid, "rootD", P.copy(), logZ.copy(), np.column_stack([1.0 - p1, p1]), dict(meta))
    mk.meta.update({"K": K, "q": q.tolist(), "cell_of_atom": cell.tolist()})
    return mk


def search_d_zero(
    P: np.ndarray, logZ: np.ndarray, meta: dict, nus: tuple[float, ...], Ks: tuple[int, ...],
    targets: tuple[float, ...], starts: int, seed: int,
) -> tuple[list[dict], list[Market]]:
    rng = np.random.default_rng(seed)
    log = []
    found: list[Market] = []
    for nu in nus:
        for K in Ks:
            cell = _cells(P, logZ, K)
            for target in targets:
                best = None
                for s in range(starts):
                    theta0 = rng.normal(0.0, 2.0, size=K)

                    def resid(
                        theta: np.ndarray, nu: float = nu, K: int = K, target: float = target,
                        cell: np.ndarray = cell,
                    ) -> np.ndarray:
                        q = special.expit(theta)
                        q = np.clip(q, 1e-12, 1.0 - 1e-12)
                        mk = cell_market(P, logZ, K, q, meta, "tmp", cell=cell)
                        D = char_gap(mk, nu)
                        return np.array([D.real, D.imag, (mk.mi - target) / target])

                    try:
                        sol = optimize.least_squares(
                            resid, theta0, method="trf", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=1500,
                        )
                    except (ValueError, FloatingPointError):
                        continue
                    q = np.clip(special.expit(sol.x), 1e-12, 1.0 - 1e-12)
                    mk = cell_market(P, logZ, K, q, meta, f"rootD_nu{nu:g}_K{K}_MI{target:g}", cell=cell)
                    D = char_gap(mk, nu)
                    rec = {"D_abs": abs(D), "mi": mk.mi, "q": q.tolist(), "start": s}
                    if best is None or rec["D_abs"] + abs(rec["mi"] - target) < best["D_abs"] + abs(best["mi"] - target):
                        best = rec
                    if abs(D) <= TOL_P4B_D and abs(mk.mi - target) <= 1e-12 and mk.mi >= 0.05 - 1e-12:
                        mk.meta.update({"nu": nu, "target_mi": target, "D_abs": abs(D)})
                        found.append(mk)
                        break
                log.append({
                    "nu": nu, "K": K, "target_mi": target, "starts_tried": s + 1,
                    "best_D_abs": None if best is None else best["D_abs"],
                    "best_mi": None if best is None else best["mi"],
                    "root_found": bool(found and found[-1].mid == f"rootD_nu{nu:g}_K{K}_MI{target:g}"),
                })
    return log, found


def pinned_roots(P: np.ndarray, logZ: np.ndarray, meta: dict) -> tuple[list[dict], list[Market]]:
    """Build the markets of PINNED_ROOTS and check each: the same cells, |D(nu)| <= TOL_P4B_D,
    and the mutual information within 1e-12 of its target."""
    log = []
    found: list[Market] = []
    for root in PINNED_ROOTS:
        nu, K, target = root["nu"], root["K"], root["target_mi"]
        cell = _cells(P, logZ, K)
        sizes = np.bincount(cell, minlength=K).tolist()
        if sizes != root["cell_sizes"]:
            msg = f"nu={nu:g}, K={K}: cells of {sizes} atoms, expected {root['cell_sizes']}"
            raise RuntimeError(msg)
        mk = cell_market(P, logZ, K, np.array(root["q"]), meta, f"rootD_nu{nu:g}_K{K}_MI{target:g}", cell=cell)
        D = char_gap(mk, nu)
        if abs(D) > TOL_P4B_D or abs(mk.mi - target) > 1e-12:
            msg = f"nu={nu:g}, K={K}: |D(nu)| = {abs(D):.3e} and MI = {mk.mi!r} against the target {target:g}"
            raise RuntimeError(msg)
        mk.meta.update({"nu": nu, "target_mi": target, "D_abs": abs(D)})
        found.append(mk)
        log.append({"nu": nu, "K": K, "target_mi": target, "root_pinned": True, "D_abs": abs(D), "mi": mk.mi})
    return log, found


# --------------------------------------------------------------------------------------
# P4c: the same construction on a market that satisfies (SM) exactly.
# Two steps, log xi_t i.i.d. N(-sigma^2/2, sigma^2) under P, so Z_1 is lognormal (full
# range) and xi_2 has a density on (0, inf) around 1 ((SM) at t = 2).
# G is binary and constant on K equal-mass cells of L = log Z_2 ~ N(mu, s^2).
# --------------------------------------------------------------------------------------

LN_SIGMA = 1.5
LN_T = 2


def ln_geometry(K: int) -> tuple[float, float, np.ndarray]:
    mu = -LN_T * LN_SIGMA**2 / 2.0
    s = math.sqrt(LN_T) * LN_SIGMA
    zedges = special.ndtri(np.linspace(0.0, 1.0, K + 1))  # standard-normal quantiles; +-inf at the ends
    return mu, s, zedges


def ln_cell_cf(mu: float, s: float, zedges: np.ndarray, nu: float) -> np.ndarray:
    """c_k = E[exp(i nu L); cell k] for L ~ N(mu, s^2), exact by completing the square."""
    shift = 1j * nu * s

    def cdf(z: float) -> complex:
        if np.isposinf(z):
            return 1.0 + 0.0j
        if np.isneginf(z):
            return 0.0 + 0.0j
        return 0.5 * (1.0 + special.erf((z - shift) / math.sqrt(2.0)))

    vals = np.array([cdf(z) for z in zedges])
    return np.exp(1j * nu * mu - 0.5 * (nu * s) ** 2) * np.diff(vals)


def ln_D_mi(q: np.ndarray, cf: np.ndarray, nu: float) -> tuple[complex, float, float]:
    K = len(q)
    Pk = np.full(K, 1.0 / K)
    pi1 = float(Pk @ q)
    pi0 = 1.0 - pi1
    m = (np.exp(1j * nu * math.log(pi0)) * (1.0 - q) ** (1.0 - 1j * nu)
         + np.exp(1j * nu * math.log(pi1)) * q ** (1.0 - 1j * nu))
    D = complex(np.sum(cf * (m - 1.0)))
    mi = float(np.sum(Pk * (special.xlogy(q, q / pi1) + special.xlogy(1.0 - q, (1.0 - q) / pi0))))
    return D, mi, pi1


_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _ln_cell_int(fn, mu: float, s: float, za: float, zb: float) -> float:  # noqa: ANN001
    """E[fn(L); z in (za, zb)] with L = mu + s z, z standard normal (adaptive quadrature).

    For integrands that stay bounded or grow at most polynomially in L (log, sine).
    """

    def integrand(z: float) -> float:
        return math.exp(-0.5 * z * z - _LOG_SQRT_2PI) * float(fn(mu + s * z))

    val, _ = integrate.quad(integrand, za, zb, epsabs=1e-14, epsrel=1e-12, limit=400)
    return val


def _ln_cell_int_exp(logf, mu: float, s: float, za: float, zb: float) -> float:  # noqa: ANN001
    """E[exp(logf(L)); z in (za, zb)] evaluated in log space.

    CRRA kernels grow like exp(|b| L); at the extreme z that quadrature samples on an
    infinite interval the Gaussian weight underflows to 0 while the kernel overflows, and
    their product is 0 * inf = NaN. Adding the exponents first keeps the integrand finite.
    """

    def integrand(z: float) -> float:
        return math.exp(-0.5 * z * z - _LOG_SQRT_2PI + float(logf(mu + s * z)))

    val, _ = integrate.quad(integrand, za, zb, epsabs=1e-14, epsrel=1e-12, limit=400)
    return val


def ln_values_by_quadrature(q: np.ndarray, ut: Utility, xs: np.ndarray = X_GRID) -> dict[str, Any]:
    """V_T(x) on the lognormal market by adaptive quadrature -- no characteristic function used."""
    K = len(q)
    mu, s, zedges = ln_geometry(K)
    pi1 = float(np.mean(q))
    pi0 = 1.0 - pi1
    shifts = [(1.0 - q, math.log(pi0) - np.log(1.0 - q)), (q, math.log(pi1) - np.log(q))]

    def psi_int(s_: float, shift: float, k: int) -> float:
        return _ln_cell_int_exp(lambda L: ut.log_psi(np.float64(s_ + L + shift)), mu, s, zedges[k], zedges[k + 1])

    def phi_int(s_: float, shift: float, k: int) -> float:
        if ut.family == "crra":
            (g,) = ut.params
            b = g / (g - 1.0)
            return _ln_cell_int_exp(lambda L: b * (s_ + L + shift), mu, s, zedges[k], zedges[k + 1]) / g
        return _ln_cell_int(lambda L: ut.phi(np.float64(s_ + L + shift)), mu, s, zedges[k], zedges[k + 1])

    def budget_F(s_: float) -> float:
        return sum(psi_int(s_, 0.0, k) for k in range(K))

    def budget_D(s_: float) -> float:
        return sum(w[k] * psi_int(s_, float(sh[k]), k) for w, sh in shifts for k in range(K))

    def root(budget, lx: float) -> float:  # noqa: ANN001
        def F(s_: float) -> float:
            return math.log(budget(s_)) - s_ - lx

        lo, hi = -lx - 2.0, -lx + 2.0
        while F(lo) <= 0:
            lo -= 2.0
        while F(hi) >= 0:
            hi += 2.0
        return optimize.brentq(F, lo, hi, xtol=1e-14, rtol=4 * EPS64)

    V = []
    for x in xs:
        lx = math.log(x)
        sF = root(budget_F, lx)
        sD = root(budget_D, lx)
        uF = sum(phi_int(sF, 0.0, k) for k in range(K))
        uD = sum(w[k] * phi_int(sD, float(sh[k]), k) for w, sh in shifts for k in range(K))
        V.append(uD - uF)
    V_arr = np.array(V)
    return {"V": V_arr.tolist(), "rV": constant_fit_residual(V_arr)}


def p4c_rich_market(starts: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    nu = 1.0
    search = []
    root = None
    for K in (4, 6, 8):
        mu, s, zedges = ln_geometry(K)
        cf = ln_cell_cf(mu, s, zedges, nu)
        cf_total_err = abs(complex(np.sum(cf)) - np.exp(1j * nu * mu - 0.5 * (nu * s) ** 2))
        for target in (0.05, 0.1):
            best = None
            for st in range(starts):
                theta0 = rng.normal(0.0, 2.0, size=K)

                def resid(theta: np.ndarray, cf: np.ndarray = cf, target: float = target) -> np.ndarray:
                    q = np.clip(special.expit(theta), 1e-12, 1.0 - 1e-12)
                    D, mi, _ = ln_D_mi(q, cf, nu)
                    return np.array([D.real, D.imag, (mi - target) / target])

                sol = optimize.least_squares(resid, theta0, method="trf", xtol=1e-15, ftol=1e-15,
                                             gtol=1e-15, max_nfev=2000)
                q = np.clip(special.expit(sol.x), 1e-12, 1.0 - 1e-12)
                D, mi, pi1 = ln_D_mi(q, cf, nu)
                if best is None or abs(D) < best["D_abs"]:
                    best = {"D_abs": abs(D), "mi": mi, "q": q.tolist(), "pi1": pi1}
                if abs(D) <= 1e-12 and abs(mi - target) <= 1e-12:
                    break
            rec = {"K": K, "target_mi": target, "starts_tried": st + 1, "cf_total_err": cf_total_err, **best}
            search.append(rec)
            if root is None and best["D_abs"] <= 1e-12 and abs(best["mi"] - target) <= 1e-12:
                root = rec
    out: dict[str, Any] = {"sigma": LN_SIGMA, "T": LN_T, "nu": nu, "search": search, "root": root, "cells": []}
    if root is None:
        return out
    q = np.array(root["q"])
    mi = root["mi"]
    utils = [Utility("log", "log", (), 0, True), Utility("crra_0.5", "crra", (0.5,), +1, True)]
    utils += [Utility(f"sine_{e:g}_nu1", "sine", (e, 1.0), 2, True) for e in (0.1, 0.3, 0.6)]
    for ut in utils:
        t0 = time.perf_counter()
        r = ln_values_by_quadrature(q, ut)
        V = np.array(r["V"])
        out["cells"].append({
            "market": f"gaussian_K{root['K']}", "utility": ut.uid, "family": ut.family, "mi": mi,
            "x": X_GRID.tolist(), "V_decoupled": r["V"], "rV_decoupled": r["rV"],
            "V_over_MI_max_rel_err": float(np.max(np.abs(V / mi - 1.0))),
            "wall_s": time.perf_counter() - t0,
        })
    return out


# --------------------------------------------------------------------------------------
# P0: the orthogonal route -- direct constrained optimization, no density factor, no y.
# --------------------------------------------------------------------------------------


def perpath_f_market(T: int, p_alt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-path atoms of the F-market: returns (P_O, Q, P_0, P_1) over the 2^T paths."""
    paths = np.array([[(i >> t) & 1 for t in range(T)] for i in range(2**T)])
    k = paths.sum(axis=1)
    P0 = 0.5**T * np.ones(2**T)
    P1 = p_alt**k * (1 - p_alt) ** (T - k)
    Q = 0.5**T * np.ones(2**T)
    PO = 0.5 * P0 + 0.5 * P1
    return PO, Q, P0, P1


def perpath_m_market(b: int, T: int, kappa: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = np.arange(-(b - 1), b, 2, dtype=float)
    delta = 0.3 / (b - 1)
    c = float(special.logsumexp(delta * m) - math.log(b))
    idx = np.array(np.meshgrid(*[np.arange(b)] * T, indexing="ij")).reshape(T, -1).T
    logZ = (delta * m[idx]).sum(axis=1) - T * c
    P = np.full(len(logZ), 1.0 / len(logZ))
    p1 = special.expit(kappa * logZ)
    return P, logZ, np.column_stack([1.0 - p1, p1])


def direct_opt(
    w: np.ndarray, qprice: np.ndarray, groups: list[np.ndarray], ut: Utility, x: float, seed: int,
) -> dict[str, Any]:
    """max sum w U(X) s.t. sum_{i in group} qprice_i X_i = x for each group; X = exp(v)."""
    n = len(w)
    rng = np.random.default_rng(seed)

    def f(v: np.ndarray) -> tuple[float, np.ndarray]:
        X = np.exp(v)
        val = -math.fsum(w * ut.U(X))
        grad = -(w * ut.Uprime(X) * X)
        return val, grad

    cons = []
    for grp in groups:

        def cfun(v: np.ndarray, grp: np.ndarray = grp) -> float:
            return math.fsum(qprice[grp] * np.exp(v[grp])) - x

        def cjac(v: np.ndarray, grp: np.ndarray = grp) -> np.ndarray:
            jac = np.zeros(n)
            jac[grp] = qprice[grp] * np.exp(v[grp])
            return jac

        cons.append({"type": "eq", "fun": cfun, "jac": cjac})
    best = None
    for s in range(8):
        v0 = math.log(x) + (0.0 if s == 0 else rng.normal(0.0, 0.3, size=n))
        v0 = np.full(n, math.log(x)) if s == 0 else v0
        sol = optimize.minimize(
            f, v0, jac=True, method="SLSQP", constraints=cons,
            options={"ftol": 1e-16, "maxiter": 5000},
        )
        feas = max(abs(c["fun"](sol.x)) for c in cons) / x
        if feas > 1e-10:
            continue
        if best is None or sol.fun < best.fun:
            best = sol
    if best is None:
        return {"ok": False}
    X = np.exp(best.x)
    return {"ok": True, "u": -best.fun, "X": X, "nit": int(best.nit)}


def p0_route() -> dict[str, Any]:
    """Check P0: direct optimization on two small per-path markets, with no density factor
    and no dual parameter, against the closed forms.  The candidate density factor
    p_g/pi_g, the reciprocal of R_G = pi_g/p_g, is evaluated beside it and must miss."""
    utils = [u for u in make_utilities(()) if u.family in ("log", "crra") and u.uid != "crra_0.75"]
    instances = []
    PO, Q, P0, P1 = perpath_f_market(3, 0.8)
    pF = np.column_stack([0.5 * P0 / PO, 0.5 * P1 / PO])
    instances.append(("F_perpath_T3_palt0.8", PO, np.log(Q / PO), pF))
    Pm, logZm, pm = perpath_m_market(3, 2, 3.0)
    instances.append(("M_perpath_b3_T2_kappa3", Pm, logZm, pm))
    rows = []
    for name, P, logZ, p in instances:
        mk = Market(name, "P0", P, logZ, p)
        Qw = P * np.exp(logZ)
        pi = mk.pi
        n = len(P)
        Pbar = mk.Pbar
        Qbar = Qw[:, None] * pi[None, :]
        flat_w = Pbar.ravel()
        flat_q = Qbar.ravel()
        all_idx = np.arange(2 * n)
        g_groups = [np.arange(g, 2 * n, 2) for g in range(2)]
        # the reciprocal density factor: Z' = Z * p_g / pi_g against the joint law
        logZrec = logZ[:, None] + np.log(p) - np.log(pi)[None, :]
        cond_mean_recip = np.sum(p * np.exp(np.log(p) - np.log(pi)[None, :]), axis=1)
        for ut in utils:
            for x in (1.0, 10.0):
                lx = math.log(x)
                dec = direct_opt(flat_w, flat_q, [all_idx], ut, x, seed=1)
                perg = direct_opt(flat_w, flat_q / np.repeat(pi[None, :], n, axis=0).ravel(), g_groups, ut, x, seed=2)
                base = direct_opt(P, Qw, [np.arange(n)], ut, x, seed=3)
                # closed forms
                sD, _ = solve_s(lx, np.log(Pbar).ravel(), mk.logZG.ravel(), ut)
                uD_cf = fexp(Pbar.ravel(), ut.phi(sD + mk.logZG.ravel()))
                sL, _ = solve_s(lx, np.log(Pbar).ravel(), logZrec.ravel(), ut)
                uL_cf = fexp(Pbar.ravel(), ut.phi(sL + logZrec.ravel()))
                uS_cf = 0.0
                for g in range(2):
                    lw = np.log(Pbar[:, g]) - math.log(pi[g])
                    sg, _ = solve_s(lx, lw, mk.logZG[:, g], ut)
                    uS_cf += fexp(Pbar[:, g], ut.phi(sg + mk.logZG[:, g]))
                sF, _ = solve_s(lx, np.log(P), logZ, ut)
                uF_cf = fexp(P, ut.phi(sF + logZ))
                EJ = fexp(P, ut.phi(sF + logZ) - ut.psi(sF + logZ))
                y = math.exp(sF)

                def rel(a: float, b: float) -> float:
                    return abs(a - b) / max(abs(b), 1e-300)

                row = {
                    "instance": name, "utility": ut.uid, "x": x,
                    "decoupled_direct": dec.get("u"), "decoupled_closed_correct": uD_cf,
                    "decoupled_closed_reciprocal_R": uL_cf,
                    "per_g_direct": perg.get("u"), "per_g_closed": uS_cf,
                    "base_direct": base.get("u"), "base_closed": uF_cf,
                    "rel_err_decoupled_vs_correct": rel(dec["u"], uD_cf) if dec["ok"] else None,
                    "rel_err_decoupled_vs_reciprocal_R": rel(dec["u"], uL_cf) if dec["ok"] else None,
                    "rel_err_per_g": rel(perg["u"], uS_cf) if perg["ok"] else None,
                    "rel_err_base": rel(base["u"], uF_cf) if base["ok"] else None,
                    "rel_diff_decoupled_vs_per_g": rel(uD_cf, uS_cf),
                    "vt_dual_plus_rel_err": rel(base["u"] - x * y, EJ) if base["ok"] else None,
                    "vt_dual_minus_rel_err": rel(base["u"] - x * y, -EJ) if base["ok"] else None,
                    "reciprocal_R_conditional_mean_max": float(np.max(cond_mean_recip)),
                    "reciprocal_R_conditional_mean_min": float(np.min(cond_mean_recip)),
                }
                if dec["ok"]:
                    # implied density factor from the first-order condition of the direct optimum
                    Xs = dec["X"].reshape(n, 2)
                    implied = ut.Uprime(Xs) / np.exp(logZ)[:, None]  # proportional to R_G
                    correct = pi[None, :] / p
                    reciprocal = p / pi[None, :]
                    for key, cand in (("implied_vs_correct_R", correct), ("implied_vs_reciprocal_R", reciprocal)):
                        lam = math.exp(float(np.mean(np.log(implied) - np.log(cand))))
                        row[key + "_max_rel_dev"] = float(np.max(np.abs(implied / (lam * cand) - 1.0)))
                rows.append(row)
    return {"rows": rows}


# --------------------------------------------------------------------------------------
# Driver.
# --------------------------------------------------------------------------------------


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, np.floating | float):
        v = float(o)
        return v if math.isfinite(v) else str(v)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def build_markets(smoke: bool) -> tuple[list[Market], list[dict]]:
    markets: list[Market] = []
    skipped: list[dict] = []
    f_T = (4, 8) if smoke else (4, 8, 16, 32)
    f_mi = (0.001, 0.05) if smoke else (0.001, 0.005, 0.01, 0.02, 0.05, 0.1)
    for T in f_T:
        for mi in f_mi:
            markets.append(f_market_for_mi(T, mi))
    m_b = (2, 8) if smoke else (2, 4, 8)
    m_T = (8,) if smoke else (4, 8, 16)
    m_mi = (0.05, 0.2) if smoke else (0.05, 0.1, 0.2, 0.4)
    for b in m_b:
        for T in m_T:
            for mi in m_mi:
                mk = m_market_for_mi(b, T, mi)
                if mk is None:
                    skipped.append({"market": f"M_b{b}_T{T}_MI{mi:g}", "reason": "target MI unreachable"})
                else:
                    markets.append(mk)
    base_f = f_market_for_mi(8, 0.05)
    markets.append(trivial_market(base_f, "trivial_F_T8"))
    P, logZ, meta = m_lattice(8, 8)
    markets.append(trivial_market(Market("tmp", "M", P, logZ, np.full((len(P), 2), 0.5), meta), "trivial_M_b8_T8"))
    return markets, skipped


def evaluate(results: dict[str, Any]) -> dict[str, Any]:  # noqa: PLR0912, PLR0915
    cells = results["cells"]
    v: dict[str, Any] = {}

    def sel(pred) -> list[dict]:  # noqa: ANN001
        return [c for c in cells if pred(c)]

    nontriv = lambda c: not c["market"].startswith("trivial")  # noqa: E731
    # P0
    p0 = results["p0"]["rows"]
    nonlog = [r for r in p0 if r["utility"] != "log"]
    logr = [r for r in p0 if r["utility"] == "log"]
    v["P0a_decoupled_vs_correct_max_rel_err"] = max(r["rel_err_decoupled_vs_correct"] for r in p0)
    v["P0a_decoupled_vs_reciprocal_R_min_rel_err_nonlog"] = min(r["rel_err_decoupled_vs_reciprocal_R"] for r in nonlog)
    v["P0a_implied_R_vs_correct_max_dev"] = max(r["implied_vs_correct_R_max_rel_dev"] for r in p0)
    v["P0a_implied_R_vs_reciprocal_R_min_dev"] = min(r["implied_vs_reciprocal_R_max_rel_dev"] for r in p0)
    v["P0b_per_g_max_rel_err"] = max(r["rel_err_per_g"] for r in p0)
    v["P0b_log_formulations_max_rel_diff"] = max(r["rel_diff_decoupled_vs_per_g"] for r in logr)
    v["P0b_nonlog_formulations_min_rel_diff"] = min(r["rel_diff_decoupled_vs_per_g"] for r in nonlog)
    v["P0c_plus_max_rel_err"] = max(r["vt_dual_plus_rel_err"] for r in p0)
    v["P0c_minus_min_rel_err"] = min(r["vt_dual_minus_rel_err"] for r in p0)
    v["P0_pass"] = bool(
        v["P0a_decoupled_vs_correct_max_rel_err"] <= TOL_P0
        and v["P0a_decoupled_vs_reciprocal_R_min_rel_err_nonlog"] >= TOL_P0_MISS
        and v["P0b_per_g_max_rel_err"] <= TOL_P0
        and v["P0b_log_formulations_max_rel_diff"] <= TOL_P0
        and v["P0b_nonlog_formulations_min_rel_diff"] >= TOL_P0_FORM_DIFF
        and v["P0c_plus_max_rel_err"] <= TOL_P0
        and v["P0c_minus_min_rel_err"] >= 0.1
    )
    # P1
    logc = sel(lambda c: c["utility"] == "log" and nontriv(c))
    mi_err = [max(abs(V / c["mi"] - 1.0) for V in c["V_decoupled"] + c["V_per_g"]) for c in logc]
    v["P1_rho_max_abs_dev"] = max(c["rho_minus_1_max_abs"] for c in logc)
    v["P1_rV_max"] = max(max(c["rV_decoupled"], c["rV_per_g"]) for c in logc)
    v["P1_V_over_MI_max_rel_err"] = max(mi_err)
    v["P1_pass"] = bool(v["P1_rho_max_abs_dev"] <= TOL_P1_RHO and v["P1_rV_max"] <= TOL_P1_RV
                        and v["P1_V_over_MI_max_rel_err"] <= TOL_P1_MI)
    # P2
    inc = sel(lambda c: c["family"] in ("crra", "mix") and nontriv(c))
    v["P2_rV_min"] = min(c["rV_decoupled"] for c in inc)
    v["P2_rho_minus_1_min"] = min(c["rho_minus_1_max_abs"] for c in inc)
    crra = [c for c in inc if c["family"] == "crra"]
    v["P2_crra_rho_const_max_spread"] = max(c["rho_const_rel_spread"] for c in crra)
    slope_err = []
    for c in crra:
        g = float(c["utility"].split("_")[1])
        slope_err.append(abs(c["slope_decoupled"] - g))
    v["P2_crra_slope_max_abs_err"] = max(slope_err)
    v["P2_cells_below_rV_threshold"] = [
        {"market": c["market"], "utility": c["utility"], "rV": c["rV_decoupled"]}
        for c in inc if c["rV_decoupled"] < TOL_P2_RV
    ]
    v["P2_pass"] = bool(v["P2_rV_min"] >= TOL_P2_RV and v["P2_rho_minus_1_min"] >= 100 * 1e-14
                        and v["P2_crra_rho_const_max_spread"] <= TOL_P2_RHO_CONST
                        and v["P2_crra_slope_max_abs_err"] <= TOL_P2_SLOPE)
    # P3
    js = results["jensen_signs"]
    one_signed = [r for r in js if r["curvature"] in (1, -1)]
    v["P3_min_predicted_sign_fraction"] = min(
        r["predicted_sign_fraction"] for r in one_signed if r["predicted_sign_fraction"] is not None
    )
    sine_js = [r for r in js if r["curvature"] == 2]
    v["P3_sine_markets_with_both_signs"] = sum(1 for r in sine_js if r["pos"] > 0 and r["neg"] > 0)
    v["P3_pass"] = bool(v["P3_min_predicted_sign_fraction"] == 1.0 and v["P3_sine_markets_with_both_signs"] >= 1)
    # P4a
    prof = results["psi_gap_profiles"]
    v["P4a_min_sign_changes"] = min(r["sign_changes"] for r in prof)
    v["P4a_max_gap_at_zero"] = max(r["max_abs_gap_at_zero"] for r in prof if r["n_zeros"])
    v["P4a_max_fourier_err"] = max(r["fourier_form_max_abs_err"] for r in prof)
    v["P4a_pass"] = bool(v["P4a_min_sign_changes"] >= 1 and v["P4a_max_gap_at_zero"] <= 1e-13
                         and v["P4a_max_fourier_err"] <= 1e-13)
    # P4b: the sine utility at the market's root frequency must be flat; the other frequency not
    p4b_nu = {m["market"]: m.get("nu") for m in results["markets"] if m["kind"] == "rootD"}

    def _on_root(c: dict, match: bool) -> bool:
        if c["market"] not in p4b_nu or c["family"] != "sine" or not c["in_class"] or c["nu"] is None:
            return False
        return (abs(c["nu"] - p4b_nu[c["market"]]) < 1e-12) == match

    p4b = sel(lambda c: _on_root(c, True))
    p4b_off = sel(lambda c: _on_root(c, False))
    v["P4b_root_found"] = bool(p4b)
    v["P4b_markets"] = {k: {"nu": nu} for k, nu in p4b_nu.items()}
    if p4b:
        v["P4b_rV_decoupled_max"] = max(c["rV_decoupled"] for c in p4b)
        v["P4b_rV_per_g_range"] = [min(c["rV_per_g"] for c in p4b), max(c["rV_per_g"] for c in p4b)]
        v["P4b_V_over_MI_max_rel_err"] = max(
            max(abs(V / c["mi"] - 1.0) for V in c["V_decoupled"]) for c in p4b
        )
        v["P4b_off_frequency_rV_range"] = (
            [min(c["rV_decoupled"] for c in p4b_off), max(c["rV_decoupled"] for c in p4b_off)] if p4b_off else None
        )
        v["P4b_pass"] = bool(v["P4b_rV_decoupled_max"] <= TOL_P4B_RV)
    else:
        v["P4b_pass"] = False
    # P4c: the construction on a market satisfying (SM), values by adaptive quadrature
    p4c = results.get("gaussian_market") or {}
    v["P4c_root_found"] = bool(p4c.get("root"))
    v["P4c_search"] = [
        {k: r[k] for k in ("K", "target_mi", "D_abs", "mi", "starts_tried")} for r in p4c.get("search", [])
    ]
    if p4c.get("root"):
        pc = {c["utility"]: c for c in p4c["cells"]}
        sine = [c for c in p4c["cells"] if c["family"] == "sine"]
        v["P4c_root"] = {k: p4c["root"][k] for k in ("K", "target_mi", "D_abs", "mi", "cf_total_err")}
        v["P4c_sine_rV_max"] = max(c["rV_decoupled"] for c in sine)
        v["P4c_sine_V_over_MI_max_rel_err"] = max(c["V_over_MI_max_rel_err"] for c in sine)
        v["P4c_log_rV"] = pc["log"]["rV_decoupled"]
        v["P4c_log_V_over_MI_max_rel_err"] = pc["log"]["V_over_MI_max_rel_err"]
        v["P4c_crra_rV"] = pc["crra_0.5"]["rV_decoupled"]
        v["P4c_pass"] = bool(
            p4c["root"]["D_abs"] <= 1e-12 and p4c["root"]["mi"] >= 0.05 - 1e-12
            and v["P4c_sine_rV_max"] <= 1e-9 and v["P4c_sine_V_over_MI_max_rel_err"] <= 1e-9
            and v["P4c_crra_rV"] >= 1e-3
        )
    else:
        v["P4c_pass"] = False
    # P5
    triv = sel(lambda c: c["market"].startswith("trivial"))
    v["P5_max_abs_V_over_max_abs_uF"] = max(c["abs_V_max"] / max(c["abs_uF_max"], 1e-300) for c in triv)
    v["P5_pass"] = bool(v["P5_max_abs_V_over_max_abs_uF"] <= TOL_P5)
    # P6
    p6 = results.get("p6_fit")
    v["P6"] = p6
    v["P6_pass"] = bool(p6 and abs(p6["slope"] - 1.0) <= 0.05)
    # P7
    v["P7_max_closed_form_rel_err"] = max(
        c["max_closed_form_rel_err"] for c in cells if c["max_closed_form_rel_err"] is not None
    )
    v["P7_max_budget_residual"] = max(c["max_budget_residual"] for c in cells)
    v["P7_pass"] = bool(v["P7_max_closed_form_rel_err"] <= TOL_P7_CLOSED and v["P7_max_budget_residual"] <= TOL_P7_BUDGET)
    # P8
    binom = [c for c in inc + logc if ("F_T" in c["market"] or "_b2_" in c["market"])]
    rich = [c for c in inc + logc if ("_b4_" in c["market"] or "_b8_" in c["market"])]
    v["P8_binomial_inclass_nonlog_rV_min"] = min(c["rV_decoupled"] for c in binom if c["family"] != "log")
    v["P8_rich_inclass_nonlog_rV_min"] = min(c["rV_decoupled"] for c in rich if c["family"] != "log")
    v["P8_binomial_log_rV_max"] = max(c["rV_decoupled"] for c in binom if c["family"] == "log")
    v["P8_pass"] = bool(v["P8_binomial_inclass_nonlog_rV_min"] >= TOL_P2_RV and v["P8_binomial_log_rV_max"] <= TOL_P1_RV)
    # P9
    v["P9_per_g_inclass_nonlog_rV_min"] = min(c["rV_per_g"] for c in inc)
    v["P9_VD_minus_VS_min"] = min(c["VD_minus_VS_min"] for c in cells if nontriv(c) and c["in_class"])
    v["P9_crra_per_g_fit_max_rel_err"] = max(c["c_per_g_fit_rel_err"] for c in crra)
    v["P9_minkowski_identity_max_rel_err"] = max(c["minkowski_identity_max_rel_err"] for c in crra)
    v["P9_pass"] = bool(v["P9_per_g_inclass_nonlog_rV_min"] >= TOL_P2_RV and v["P9_VD_minus_VS_min"] >= -1e-12
                        and v["P9_crra_per_g_fit_max_rel_err"] <= 1e-9)
    # P10
    v["P10_max_residual"] = max(c["max_p10_residual"] for c in cells)
    v["P10_pass"] = bool(v["P10_max_residual"] <= TOL_P10)
    return v


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the results are written; never results/")
    ap.add_argument("--smoke", action="store_true", help="a reduced grid, for a quick check")
    ap.add_argument("--search-roots", action="store_true",
                    help="search for the two markets with D(nu) = 0 instead of building the pinned ones; "
                         "the solution set is not unique when K > 2, so the default fixes the two markets "
                         "the reported figures use")
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    sine_eps = (0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6)
    utils = make_utilities(sine_eps)
    results: dict[str, Any] = {
        "mode": "smoke" if args.smoke else "production",
        "x_grid": X_GRID.tolist(), "thresholds": {k: v for k, v in globals().items() if k.startswith("TOL_")},
    }
    stage: dict[str, float] = {}
    t = time.perf_counter()
    results["utility_selftest"] = selftest_utilities(utils)
    markets, skipped = build_markets(args.smoke)
    results["skipped_markets"] = skipped
    stage["selftest_and_markets"] = time.perf_counter() - t

    # P4b: the D(nu) = 0 construction on the richest lattice market. The solution set is not
    # unique when K > 2, so the default fixes the two markets the reported figures use;
    # --search-roots searches and keeps the first root found per frequency. The smoke grid's
    # lattice is smaller, so it searches.
    t = time.perf_counter()
    P, logZ, meta = m_lattice(8, 8 if args.smoke else 16)
    if args.search_roots or args.smoke:
        log, found = search_d_zero(
            P, logZ, meta, nus=(1.0, 2.0), Ks=(3, 4, 6), targets=(0.05, 0.1),
            starts=10 if args.smoke else 40, seed=20260910,
        )
    else:
        log, found = pinned_roots(P, logZ, meta)
    results["p4b_search"] = log
    p4b_markets: list[Market] = []
    for mk in found:
        if all(abs(m.meta["nu"] - mk.meta["nu"]) > 1e-12 for m in p4b_markets):
            p4b_markets.append(mk)
    markets.extend(p4b_markets)
    stage["p4b_search"] = time.perf_counter() - t

    results["markets"] = [
        {"market": mk.mid, "kind": mk.kind, "n_atoms": len(mk.P), "mi": mk.mi,
         "pi": mk.pi.tolist(), "sumP": math.fsum(mk.P), "sumQ": math.fsum(mk.P * np.exp(mk.logZ)),
         **{k: v for k, v in mk.meta.items() if k not in ("cell_of_atom",)}}
        for mk in markets
    ]

    t = time.perf_counter()
    cells = []
    for mk in markets:
        mk_utils = utils
        if mk.kind == "rootD":
            # both frequencies on the same market: the root frequency should be flat, the other not
            mk_utils = [u for u in utils if u.family != "sine"]
            for nu_i in (1.0, 2.0):
                eps_ok = tuple(e for e in sine_eps if e * math.sqrt(1 + nu_i * nu_i) < 1.0)
                mk_utils += [u for u in make_utilities(eps_ok, nu=nu_i) if u.family == "sine"]
        for ut in mk_utils:
            cells.append(run_market_utility(mk, ut))
    results["cells"] = cells
    stage["cells"] = time.perf_counter() - t

    # P4c: the same construction on a Gaussian market, which satisfies (SM); values by
    # adaptive quadrature
    t = time.perf_counter()
    results["gaussian_market"] = p4c_rich_market(starts=10 if args.smoke else 40, seed=20260911)
    stage["p4c"] = time.perf_counter() - t

    # P3 and P4a
    t = time.perf_counter()
    log_y = np.linspace(-18.0, 18.0, 181)
    js = []
    prof = []
    # the markets built to MI >= 0.05, selected by their construction target so that rounding
    # in the computed MI cannot change the set
    probe = [mk for mk in markets if mk.kind in ("F", "M") and mk.meta["target_mi"] >= 0.05]
    for mk in probe:
        for ut in utils:
            if ut.family == "log" or (ut.family == "sine" and ut.params[0] not in (0.1, 0.4)):
                continue
            r = jensen_gap_signs(mk, ut, log_y)
            r.update({"market": mk.mid, "utility": ut.uid, "curvature": ut.curvature})
            js.append(r)
            if ut.family == "sine":
                pr = psi_gap_profile(mk, ut, np.linspace(-18.0, 18.0, 721))
                pr.update({"market": mk.mid, "utility": ut.uid})
                prof.append(pr)
    results["jensen_signs"] = js
    results["psi_gap_profiles"] = prof
    stage["jensen_and_psi_gap"] = time.perf_counter() - t

    # P6: r_V ~ eps at fixed D != 0 (generic market), eps -> 0 regime
    p6_mk = next((mk for mk in markets if mk.mid in ("M_b8_T16_MI0.2", "M_b8_T8_MI0.2")), None)
    if p6_mk is not None:
        pts = []
        for c in cells:
            if c["market"] == p6_mk.mid and c["family"] == "sine":
                eps = float(c["utility"].split("_")[1])
                if eps <= 0.1:
                    pts.append((eps, c["rV_decoupled"]))
        pts.sort()
        A = np.column_stack([np.log([p[0] for p in pts]), np.ones(len(pts))])
        coef, *_ = np.linalg.lstsq(A, np.log([p[1] for p in pts]), rcond=None)
        results["p6_fit"] = {"market": p6_mk.mid, "points": pts, "slope": float(coef[0]),
                             "D_abs": abs(char_gap(p6_mk, 1.0))}

    t = time.perf_counter()
    results["p0"] = p0_route()
    stage["p0"] = time.perf_counter() - t
    results["verdicts"] = evaluate(results)
    results["wall_s"] = time.perf_counter() - t_start
    results["stage_wall_s"] = stage

    # per-cell rows
    rows = []
    for c in cells:
        for form in ("decoupled", "per_g"):
            rows.append({
                "cell_id": f"{c['market']}|{c['utility']}|{form}",
                "config": {"market": c["market"], "utility": c["utility"], "formulation": form,
                           "x_grid": c["x"]},
                "measurements": {
                    "mi": c["mi"],
                    "V": c["V_decoupled"] if form == "decoupled" else c["V_per_g"],
                    "rV": c["rV_decoupled"] if form == "decoupled" else c["rV_per_g"],
                    "slope": c["slope_decoupled"] if form == "decoupled" else c["slope_per_g"],
                    "rho": c["rho"] if form == "decoupled" else None,
                    "max_budget_residual": c["max_budget_residual"],
                },
                "wall_s": c["wall_s"],
                "exit_status": "ok",
            })
    for c in results["gaussian_market"].get("cells", []):
        rows.append({
            "cell_id": f"{c['market']}|{c['utility']}|decoupled",
            "config": {"market": c["market"], "utility": c["utility"], "formulation": "decoupled",
                       "x_grid": c["x"], "route": "adaptive quadrature"},
            "measurements": {"mi": c["mi"], "V": c["V_decoupled"], "rV": c["rV_decoupled"],
                             "V_over_MI_max_rel_err": c["V_over_MI_max_rel_err"]},
            "wall_s": c["wall_s"],
            "exit_status": "ok",
        })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{NAME}{'_smoke' if args.smoke else ''}"
    n_rows = write_cells(args.out_dir / f"{stem}_cells.jsonl", _jsonable(rows), smoke=args.smoke)
    out_json = args.out_dir / f"{stem}.json"
    out_json.write_text(json.dumps(_jsonable(results), indent=1, sort_keys=True))
    print(json.dumps(_jsonable(results["verdicts"]), indent=1, sort_keys=True))
    print(f"wall {results['wall_s']:.1f}s -> {out_json} and {n_rows} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
