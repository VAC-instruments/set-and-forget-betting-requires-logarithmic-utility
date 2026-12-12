r"""The finite-step numeraire on geometric Brownian motion: the Merton correction.

Writes ``merton_finite_step_gbm.json`` and ``merton_finite_step_quadrature.json``, the stored
results of the same names in ``results/``.

One risky asset ``dS = S(mu dt + sigma dW)``, ``mu = 0.05``, ``sigma = 0.2``, no risk-free rate
(``r = 0``). A constant-fraction strategy holds fraction ``pi`` of wealth in the risky asset and
``1 - pi`` in cash. CRRA ``U_gamma`` with relative risk aversion ``gamma`` has the Merton fraction
``pi(gamma) = mu/(gamma sigma^2)``; ``gamma = 1`` is log utility and ``pi* = mu/sigma^2`` is the
continuous-time Kelly fraction.

1. **Numeraire dominance.** The discrete-market log-optimal terminal wealth ``X*`` is the
   numeraire: ``E[X_T / X*_T] <= 1`` for every admissible ``X``. At the four finer steps the
   benchmark fraction is the root of the first-order condition, which makes each one-step ratio
   mean-one under the quadrature law, so the expectation there is exactly ``1`` for every
   constant-fraction competitor, and the unbiased ratio estimates scatter across ``1``. At the
   quarterly step the quadrature caps the benchmark fraction at ``1.187150``, below the root
   ``1.248`` of the first-order condition over all but the four smallest nodes; against that
   benchmark a competitor that holds more than the cap has an expectation above ``1``, and one
   that holds less has an expectation below ``1``. A non-positive one-step gross return is
   clipped, which occurs for the fraction-5 investor at the monthly and quarterly steps.

2. **The finite-step Merton correction is O(Delta t).** The observable free of Monte-Carlo noise
   is the growth-rate gap per unit time ``g_cont - g_disc(Delta t)/Delta t``, where
   ``g_cont = mu^2/(2 sigma^2)`` and ``g_disc(Delta t)`` is the exact discrete log-optimal
   per-step growth, computed by Gauss-Hermite quadrature. Its log-log slope is fit on the small
   steps; the monthly and quarterly cells, too coarse for the asymptotic regime, are reported
   separately. The gap ``|pi_hat(Delta t) - pi*|`` between the discrete and continuous optimal
   fractions is a companion O(Delta t) signal. The coupled (common-random-number) log-wealth gap
   ``E[log X^disc(pi*)] - E[log X^cont(pi*)]`` is reported as a secondary diagnostic: under the
   coupling its leading term cancels.

3. **The cost of a CRRA investor.** The excess ``1 - E[X^(gamma)/X*]`` is exactly ``0`` in
   expectation for every constant fraction at the four finer steps, so its estimates carry no
   signal; the fits of the excess are kept as computed. The cost appears in the growth rate,
   ``E[log X*_T] - E[log X^(gamma)_T] ~ 1/2 sigma^2 (pi_gamma - pi*)^2 T``. Since
   ``pi_gamma = pi*/gamma``, the fraction deviation is ``pi* |1/gamma - 1|``, which is not
   proportional to ``|1 - gamma|``; the fits use the fraction deviation and also record the fit
   against ``|1 - gamma|``.

Discrete dynamics. Over ``N = round(T / Delta t)`` steps the risky asset's exact GBM gross
increment is ``G_k = exp((mu - sigma^2/2) Delta t + sigma sqrt(Delta t) Z_k)``,
``Z_k ~ N(0, 1)``; the constant-fraction portfolio's one-step gross return is
``1 + pi (G_k - 1)``, so ``X_T^disc(pi) = X_0 prod_k [1 + pi (G_k - 1)]``. The continuous-time
wealth under the same increments is ``X_T^cont(pi) = X_0 exp((pi mu - pi^2 sigma^2 / 2) T +
pi sigma W_T)`` with ``W_T = sqrt(Delta t) sum_k Z_k``. Coupling both to the same ``Z`` makes the
discretization gap a low-variance estimate of the leading-order correction.

Variance reduction. Each base normal block ``Z`` is paired with ``-Z``. The two paths of a pair are
dependent, so every interval and standard error treats the pair as the resampling unit. A
cross-check against independent (non-antithetic) paths bounds the antithetic bias.

Run from this folder's parent: ``python reproduce/merton_finite_step_gbm.py --out-dir <dir>``. It
needs numpy and about 1.5 GB of memory; ``--smoke`` runs a reduced grid.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

NAME = "merton_finite_step_gbm"

# GBM market parameters (mu=0.05, sigma=0.2, r=0).
MU: float = 0.05
SIGMA: float = 0.20
R_FREE: float = 0.0

# Horizons (years) and step sizes.
DEFAULT_HORIZONS: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)
# Delta t: five steps per trading day (1/(252*5)), daily, weekly, monthly, quarterly.
DEFAULT_DTS: tuple[float, ...] = (
    1.0 / (252.0 * 5.0),
    1.0 / 252.0,
    1.0 / 52.0,
    1.0 / 12.0,
    1.0 / 4.0,
)
# CRRA relative-risk-aversion values (gamma=1 is log/numeraire).
DEFAULT_GAMMAS: tuple[float, ...] = (0.25, 0.5, 1.5, 2.0)

# Path count per cell (B = 1e5, antithetic).
DEFAULT_B: int = 100_000


# --------------------------------------------------------------------------- #
# Config.                                                                     #
# --------------------------------------------------------------------------- #


@dataclass
class RunConfig:
    """Run settings; the defaults are those of the stored run."""

    mu: float = MU
    sigma: float = SIGMA
    r_free: float = R_FREE
    horizons: tuple[float, ...] = DEFAULT_HORIZONS
    dts: tuple[float, ...] = DEFAULT_DTS
    gammas: tuple[float, ...] = DEFAULT_GAMMAS
    n_paths: int = DEFAULT_B  # antithetic pairs are B/2 base draws + their negatives
    antithetic: bool = True
    n_boot: int = 2_000  # BCa resamples for per-cell CIs
    seed: int = 42  # deterministic
    # Cap on N = T/dt for the discrete product (memory guard). Five steps per trading
    # day at T=5 gives N = 6300; at T=5 with the densest dt that is the max.
    max_steps: int = 200_000
    # Per-cell memory budget (bytes) for the (B, N) float64 path block. Large-N
    # cells reduce B toward the budget, down to the ``min_paths`` floor. The floor
    # binds on one cell (T = 5 at the finest step), whose block by the count used
    # here is 8,000 x 6,300 x 8 x 4 bytes = 1.61 GB, above the budget. The reduction
    # is LOSSLESS for the headline,
    # which is the DETERMINISTIC Gauss-Hermite growth-rate gap (zero paths). The
    # MC paths feed the Monte-Carlo means: the numeraire ratios, the per-strategy
    # mean log-wealths and the coupled gap. Those means are noisier on the capped
    # cells. The saved CIs (numeraire ratios, coupled gap) resample all antithetic
    # pairs of the cell (bca_bootstrap_mean), so they are wider there. The trajectory slice
    # is taken on a cell the cap does not reach. ~1.2 GB keeps a single laptop core happy.
    mem_budget_bytes: int = 1_200_000_000
    min_paths: int = 8_000  # floor so numeraire CIs stay usable even on dense cells

    @property
    def kelly_fraction(self) -> float:
        r"""Log-optimal (numeraire) Merton fraction ``pi* = (mu - r)/sigma^2``."""
        return (self.mu - self.r_free) / (self.sigma**2)

    def merton_fraction(self, gamma: float) -> float:
        r"""CRRA-``gamma`` Merton fraction ``pi = (mu - r)/(gamma sigma^2)``."""
        return (self.mu - self.r_free) / (gamma * self.sigma**2)

    @classmethod
    def smoke(cls) -> RunConfig:
        """Cheap smoke: 2 horizons, 3 dts, 2 gammas, few paths."""
        return cls(
            horizons=(1.0, 2.0),
            dts=(1.0 / 252.0, 1.0 / 52.0, 1.0 / 12.0),
            gammas=(0.5, 2.0),
            n_paths=4_000,
            n_boot=200,
        )


# --------------------------------------------------------------------------- #
# Core Monte-Carlo kernel: one (T, dt) cell, all strategies, coupled paths.   #
# --------------------------------------------------------------------------- #


def _normal_block(
    rng: np.random.Generator, n_paths: int, n_steps: int, antithetic: bool
) -> np.ndarray:
    """Draw an ``(n_paths, n_steps)`` standard-normal block.

    With antithetic sampling, the first half is i.i.d. ``N(0, 1)`` and the
    second half is its negation, so the block is exactly mean-zero by
    construction (the odd-in-W estimator variance is reduced). When
    ``n_paths`` is odd the unpaired final row is an independent draw.
    """
    if not antithetic:
        return rng.standard_normal(size=(n_paths, n_steps))
    half = n_paths // 2
    base = rng.standard_normal(size=(half, n_steps))
    block = np.empty((2 * half, n_steps), dtype=np.float64)
    block[:half] = base
    block[half:] = -base
    if n_paths % 2 == 1:
        extra = rng.standard_normal(size=(1, n_steps))
        block = np.vstack([block, extra])
    return block


def _gh_nodes_weights(n_nodes: int = 96) -> tuple[np.ndarray, np.ndarray]:
    r"""Probabilists' Gauss-Hermite nodes/weights for ``E_Z[f(Z)]``, ``Z ~ N(0,1)``.

    Returns ``(nodes, weights)`` with ``E[f(Z)] = sum_i weights_i f(nodes_i)``
    (the ``1/sqrt(2 pi)`` normalisation is folded into ``weights``). Used for
    the EXACT (zero-Monte-Carlo-noise) per-step discrete growth-rate integral.
    """
    from numpy.polynomial.hermite_e import hermegauss  # noqa: PLC0415

    nodes, w = hermegauss(n_nodes)
    return nodes, w / math.sqrt(2.0 * math.pi)


def _discrete_growth_exact(
    mu: float, sigma: float, dt: float, *, n_nodes: int = 96
) -> tuple[float, float]:
    r"""Exact per-step discrete log-optimal growth + fraction via quadrature.

    Computes ``g_disc(dt) = max_pi E[log(1 + pi (G - 1))]`` and its maximiser
    ``pi_hat``, where ``G = exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z)``,
    ``Z ~ N(0,1)``, by deterministic Gauss-Hermite quadrature (no Monte-Carlo
    noise) and a golden-section search over the no-bankruptcy interval
    ``pi in [0, pi_max)`` with ``pi_max = 1 / (1 - G_min)`` (the largest
    fraction keeping ``1 + pi (G - 1) > 0`` at the smallest quadrature node).

    The per-step growth ``g(pi)`` is strictly concave on ``(0, pi_max)``, so
    golden-section converges to the unique interior maximiser, which is then
    refined as the root of the first-order condition. ``pi_hat`` is
    the DISCRETE-market log-optimal fraction -- distinct from the
    continuous-time Kelly ``pi* = mu/sigma^2`` by an O(dt) amount, which is
    exactly the finite-step Merton correction under study. The continuous-time Kelly growth
    rate per unit time is ``g_cont = mu^2 / (2 sigma^2)`` (``r = 0``); the
    gap ``g_cont - g_disc(dt)/dt`` is the clean O(dt) observable.
    """
    nodes, w = _gh_nodes_weights(n_nodes)
    G = np.exp((mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * nodes)
    Rm1 = G - 1.0  # single-step excess returns at the quadrature nodes
    g_min = float(G.min())
    # No-bankruptcy upper bound on the fraction (strict), minus a hair.
    pi_max = (1.0 / (1.0 - g_min)) * (1.0 - 1e-9) if g_min < 1.0 else 1e6

    def growth(pi: float) -> float:
        val = 1.0 + pi * Rm1
        if np.any(val <= 0.0):
            return -1e18
        return float(np.sum(w * np.log(val)))

    # Golden-section maximisation on [lo, hi].
    lo, hi = 0.0, max(min(pi_max, 1e3), 1e-6)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - inv_phi * (hi - lo)
    x2 = lo + inv_phi * (hi - lo)
    f1, f2 = growth(x1), growth(x2)
    for _ in range(120):
        if f1 < f2:
            lo = x1
            x1, f1 = x2, f2
            x2 = lo + inv_phi * (hi - lo)
            f2 = growth(x2)
        else:
            hi = x2
            x2, f2 = x1, f1
            x1 = hi - inv_phi * (hi - lo)
            f1 = growth(x1)
        if hi - lo < 1e-12:
            break
    pi_hat = 0.5 * (lo + hi)

    # Refine on the first-order condition. Near the maximum g(pi) is flat to
    # second order, so the golden-section bracket resolves pi_hat only to about
    # 1e-6 at the finest step. The derivative sum_k w_k (G_k - 1)/(1 + pi (G_k - 1))
    # crosses zero transversally at an interior maximiser, and bisecting it
    # recovers pi_hat to float precision. At a capped step (the derivative is
    # still positive at pi_max) the golden-section value at the cap is kept.
    def slope(pi: float) -> float:
        return float(np.sum(w * Rm1 / (1.0 + pi * Rm1)))

    b_lo, b_hi = 0.0, min(pi_max, 1e3)
    if slope(b_lo) > 0.0 > slope(b_hi):
        for _ in range(200):
            mid = 0.5 * (b_lo + b_hi)
            if slope(mid) > 0.0:
                b_lo = mid
            else:
                b_hi = mid
            if b_hi - b_lo <= 4.0 * np.finfo(float).eps * max(1.0, abs(mid)):
                break
        pi_hat = 0.5 * (b_lo + b_hi)
    return growth(pi_hat), pi_hat


def _fixed_fraction_growth_exact(
    mu: float, sigma: float, dt: float, pi: float, *, n_nodes: int = 96
) -> float | None:
    r"""Exact per-step growth ``E[log(1 + pi (G - 1))]`` of a FIXED fraction ``pi``.

    Same Gauss-Hermite rule as ``_discrete_growth_exact``, with no maximisation. Returns
    ``None`` when a quadrature node makes the one-step gross return non-positive, where the
    logarithm is undefined. On the default grid, at ``pi = pi*``, that happens at the
    quarterly step only.
    """
    nodes, w = _gh_nodes_weights(n_nodes)
    G = np.exp((mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * nodes)
    val = 1.0 + pi * (G - 1.0)
    if np.any(val <= 0.0):
        return None
    return float(np.sum(w * np.log(val)))


def quadrature_table(cfg: RunConfig | None = None) -> dict:
    r"""Deterministic Gauss-Hermite quantities of the finite-step Merton table.

    For each step size: the discrete log-optimal per-step growth, its
    maximiser ``pi_hat`` (golden section refined on the first-order
    condition), the growth-rate gap ``g_cont - g_disc/dt`` and its ratio to
    ``dt``, and the fraction gap ``|pi_hat - pi*|`` and its ratio to ``dt``,
    with log-log slopes over the asymptotic steps (``dt <= 1/52``). No
    Monte-Carlo paths are drawn.
    """
    cfg = cfg or RunConfig()
    mu, sigma = cfg.mu - cfg.r_free, cfg.sigma
    pi_star = cfg.kelly_fraction
    g_cont = (cfg.mu - cfg.r_free) ** 2 / (2.0 * sigma**2) + cfg.r_free
    rows = []
    for dt in cfg.dts:
        g_disc, pi_hat = _discrete_growth_exact(mu, sigma, dt)
        gap = g_cont - g_disc / dt
        rows.append(
            {
                "dt": dt,
                "g_disc_per_step": g_disc,
                "pi_hat_disc": pi_hat,
                "growth_rate_gap": gap,
                "growth_rate_gap_over_dt": gap / dt,
                "pi_fraction_gap": abs(pi_hat - pi_star),
                "pi_fraction_gap_over_dt": abs(pi_hat - pi_star) / dt,
            }
        )
    asym_max = 1.0 / 52.0 + 1e-9
    dts = np.array([r["dt"] for r in rows if r["dt"] <= asym_max])
    grg = np.array([r["growth_rate_gap"] for r in rows if r["dt"] <= asym_max])
    pgap = np.array([r["pi_fraction_gap"] for r in rows if r["dt"] <= asym_max])
    g_slope, _, g_r2 = _ols_loglog_slope(dts, grg)
    p_slope, _, p_r2 = _ols_loglog_slope(dts, pgap)
    return {
        "description": "Deterministic Gauss-Hermite quadrature table of the finite-step Merton correction; no Monte-Carlo.",
        "mu": cfg.mu,
        "sigma": cfg.sigma,
        "r_free": cfg.r_free,
        "pi_star": pi_star,
        "g_cont_rate": g_cont,
        "rows": rows,
        "asymptotic_dt_max": asym_max,
        "growth_rate_gap_slope": g_slope,
        "growth_rate_gap_r2": g_r2,
        "pi_fraction_gap_slope": p_slope,
        "pi_fraction_gap_r2": p_r2,
    }


def run_one_cell(spec: dict) -> dict:
    r"""Run one ``(T, dt)`` cell: all strategies on a shared Brownian block.

    Returns a per-cell dict. Pure (no I/O); the caller writes the results.

    Strategies, all constant-fraction, rebalanced every ``dt``:
      * ``logopt_disc`` -- pi_hat(dt), the discrete log-optimal fraction from
                           the quadrature (the benchmark X*);
      * ``kelly_cont``  -- pi* = mu/sigma^2, the continuous-time Kelly
                           fraction applied discretely;
      * ``crra_<g>``    -- pi(g) = mu/(g sigma^2) for each CRRA gamma g;
      * ``buyhold``     -- fully invested fraction 1 (equal-weight one-asset
                           buy-and-hold; no rebalancing needed since pi=1
                           is self-financing under a single risky asset).

    For the numeraire / Merton-correction we use the discrete log-optimal
    wealth as the benchmark ``X*`` (the actual optimizer of the *discrete*
    market). The continuous-time Merton closed form is computed on the
    same realized increments for the O(dt) gap.
    """
    cfg_kwargs = dict(spec["cfg"])
    for key in ("horizons", "dts", "gammas"):
        if isinstance(cfg_kwargs.get(key), list):
            cfg_kwargs[key] = tuple(cfg_kwargs[key])
    cfg = RunConfig(**cfg_kwargs)
    T = float(spec["T"])
    dt = float(spec["dt"])
    cid = spec.get("cell_id") or cell_id_for(T, dt)

    t0 = time.time()
    try:
        n_steps = int(round(T / dt))
        if n_steps < 1:
            msg = f"n_steps={n_steps} < 1 for T={T}, dt={dt}"
            raise ValueError(msg)
        if n_steps > cfg.max_steps:
            msg = f"n_steps={n_steps} exceeds max_steps={cfg.max_steps} (T={T}, dt={dt})"
            raise ValueError(msg)

        mu, sigma = cfg.mu, cfg.sigma
        # Per-cell deterministic seed (so cells are independent + reproducible).
        cell_seed = cfg.seed + 1_000_003 * _dt_index(cfg, dt) + 31 * _T_index(cfg, T)
        rng = np.random.default_rng(cell_seed)

        # Memory-aware path cap: aim the (B, N) float64 working set (counted as
        # ~4 such arrays: Z, G, Gm1, and the independent cross-check block)
        # at the budget; the min_paths floor overrides it on the densest cell.
        # LOSSLESS for the deterministic headline; the MC
        # numeraire means are noisier on the densest-N cells, and their saved CIs
        # (all antithetic pairs resampled) are wider there.
        bytes_per_path = n_steps * 8 * 4
        cap = max(cfg.min_paths, int(cfg.mem_budget_bytes // max(bytes_per_path, 1)))
        eff_paths = min(cfg.n_paths, cap)
        # Keep the antithetic pairing even (round down to an even count).
        eff_paths = max(cfg.min_paths, (eff_paths // 2) * 2)
        paths_capped = eff_paths < cfg.n_paths

        Z = _normal_block(rng, eff_paths, n_steps, cfg.antithetic)  # (B, N)
        b_eff = Z.shape[0]

        # Exact GBM gross increment per step: G = exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z).
        drift = (mu - 0.5 * sigma**2) * dt
        vol = sigma * math.sqrt(dt)
        G = np.exp(drift + vol * Z)  # (B, N) risky-asset gross returns
        W_T = vol / sigma * Z.sum(axis=1)  # realized Brownian: sqrt(dt) * sum Z  (B,)

        pi_star = cfg.kelly_fraction  # continuous-time Kelly fraction mu/sigma^2
        Gm1 = G - 1.0  # (B, N) single-step excess returns

        # EXACT discrete-market log-optimal growth + fraction via Gauss-Hermite
        # quadrature (zero Monte-Carlo noise). pi_hat_disc is the numeraire X*
        # of the DISCRETE market; it differs from the continuous pi* by O(dt).
        # g_disc/dt vs the continuous Kelly rate g_cont = mu^2/(2 sigma^2) is
        # the clean O(dt) growth-rate gap (the headline Merton-correction
        # observable; the coupled MC log-wealth gap below is a near-noise-floor
        # secondary diagnostic because common random numbers cancel the leading
        # term). pi_hat_disc is computed exactly (not from the finite sample)
        # so the numeraire benchmark X* carries no fraction-estimation noise.
        g_disc_per_step, pi_hat_disc = _discrete_growth_exact(mu, sigma, dt)
        g_cont_rate = (mu - cfg.r_free) ** 2 / (2.0 * sigma**2) + cfg.r_free
        growth_rate_gap = g_cont_rate - g_disc_per_step / dt  # O(dt), >= 0

        # Strategy fractions. X* (the numeraire) is the discrete log-optimal;
        # 'kelly_cont' is the continuous-Kelly fraction applied discretely (a
        # near-optimal competitor, dominated by O(dt)); CRRA-gamma and
        # buy-and-hold are the off-optimal competitors.
        strategies: dict[str, float] = {
            "logopt_disc": pi_hat_disc,
            "kelly_cont": pi_star,
        }
        for g in cfg.gammas:
            strategies[f"crra_{g:g}"] = cfg.merton_fraction(g)
        strategies["buyhold"] = 1.0

        # Discrete terminal log-wealth per strategy (constant fraction pi):
        #   X_T^disc(pi) = prod_k [1 + pi (G_k - 1)];  log via sum of logs.
        # Guard against bankruptcy (1 + pi(G-1) <= 0) -- record any occurrence.
        per_strategy: dict[str, dict] = {}
        log_wealth_disc: dict[str, np.ndarray] = {}
        for name, pi in strategies.items():
            step_gross = 1.0 + pi * Gm1  # (B, N)
            n_bankrupt = int((step_gross <= 0.0).sum())
            safe = np.clip(step_gross, 1e-300, None)
            lw = np.log(safe).sum(axis=1)  # (B,) log terminal wealth
            log_wealth_disc[name] = lw
            per_strategy[name] = {
                "pi": float(pi),
                "n_bankrupt_steps": n_bankrupt,
                "mean_log_wealth_disc": float(np.mean(lw)),
            }

        # Continuous-time Merton closed form on the SAME realized increments,
        # for the continuous-Kelly fraction (the O(dt) discretization gap
        # target): log X_T^cont(pi*) = (pi* mu - pi*^2 sigma^2 / 2) T + pi* sigma W_T.
        # Both sides use pi* so the gap isolates discretization, not a fraction
        # difference (common random numbers => Monte-Carlo noise cancels).
        lw_cont_star = (pi_star * mu - 0.5 * pi_star**2 * sigma**2) * T + pi_star * sigma * W_T
        lw_disc_cont_pi = log_wealth_disc["kelly_cont"]
        gap_paths = lw_disc_cont_pi - lw_cont_star  # (B,)
        gap_mean = float(np.mean(gap_paths))
        # Interval and standard error at the level of the resampling unit (the antithetic
        # pair), over all units. The point estimate stays the mean over paths.
        gap_iv = _mean_interval(
            gap_paths, antithetic=cfg.antithetic, n_boot=cfg.n_boot, seed=cell_seed + 7
        )
        gap_lo, gap_hi, gap_se = gap_iv["ci_lo"], gap_iv["ci_hi"], gap_iv["se"]
        # Exact mean of the coupled gap, by the same Gauss-Hermite rule. The coupling removes
        # the Brownian term path by path. The mean that remains is first order in dt:
        # E[gap] = N E[log(1 + pi* (G - 1))] - (pi* mu - pi*^2 sigma^2 / 2) T. It is None where
        # a quadrature node makes 1 + pi* (G - 1) non-positive (the quarterly step).
        g_star_per_step = _fixed_fraction_growth_exact(mu, sigma, dt, pi_star)
        gap_exact: float | None = None
        gap_z: float | None = None
        if g_star_per_step is not None:
            gap_exact = float(
                n_steps * g_star_per_step - (pi_star * mu - 0.5 * pi_star**2 * sigma**2) * T
            )
            if gap_se > 0.0:
                gap_z = float((gap_mean - gap_exact) / gap_se)

        # Numeraire ratios E[X^(strategy)/X*] against the discrete X* benchmark.
        # The numeraire identity is E[X/X*] <= 1
        # for every admissible X. Where the benchmark fraction is the root of
        # the first-order condition (every step but the quarterly one), equality
        # holds for every constant fraction. The estimator
        # mean(exp(lw - lw*)) is unbiased; the statistically-correct dominance
        # verdict is "the mean ratio is not significantly above 1", i.e. the
        # BCa lower confidence bound does not exceed 1 (we cannot reject <= 1).
        lw_disc_star = log_wealth_disc["logopt_disc"]
        numeraire: dict[str, dict] = {}
        for name, lw in log_wealth_disc.items():
            ratio_paths = np.exp(lw - lw_disc_star)  # (B,)
            r_iv = _mean_interval(
                ratio_paths, antithetic=cfg.antithetic, n_boot=cfg.n_boot, seed=cell_seed + 11
            )
            r_lo, r_hi, r_se = r_iv["ci_lo"], r_iv["ci_hi"], r_iv["se"]
            mean_ratio = float(np.mean(ratio_paths))
            is_star = name == "logopt_disc"
            numeraire[name] = {
                "mean_ratio": mean_ratio,
                "ci_lo": float(r_lo),
                "ci_hi": float(r_hi),
                # Standard error of the mean at the unit level, and the mean's distance from 1
                # in those standard errors (None for the benchmark, whose ratio is constant).
                "se": float(r_se),
                "n_units": r_iv["n_units"],
                "ci_unit": r_iv["ci_unit"],
                "z_vs_one": float((mean_ratio - 1.0) / r_se) if r_se > 0.0 else None,
                # Dominance holds if the mean ratio is not significantly above 1
                # (CI lower bound <= 1 + 1e-9; that allowance is not small against a
                # pair-level interval of the continuous-Kelly competitor at the two
                # finest steps, see _ratio_check_block). X*'s own
                # ratio is exactly 1 (the equality case).
                "dominance_ok": bool(r_lo <= 1.0 + 1e-9) if not is_star else True,
                "ratio_is_one_exact": bool(is_star and abs(mean_ratio - 1.0) < 1e-12),
                # 0 in expectation for a constant fraction where the benchmark is the
                # first-order root, so not at the quarterly step (module docstring, item 1).
                "numeraire_excess": float(1.0 - mean_ratio),
                "is_benchmark": is_star,
                "gamma": _gamma_of_strategy(name, cfg),
            }

        # Independent-paths antithetic cross-check (the failure mode named before
        # the run: "antithetic gives a biased estimate"). The meaningful test is
        # on an O(1) quantity -- the discrete log-optimal mean log-wealth
        # E[log X*_T] -- NOT the near-zero coupled gap (whose relative bias is
        # ill-defined at the noise floor). We redraw WITHOUT antithetic and
        # compare the antithetic vs independent mean log-wealth; a clean
        # antithetic estimator agrees within Monte-Carlo error.
        rng2 = np.random.default_rng(cell_seed + 999_983)
        n_indep = min(eff_paths, 50_000)  # cap the cross-check cost (mem-aware)
        Zi = rng2.standard_normal(size=(n_indep, n_steps))
        Gi = np.exp(drift + vol * Zi)
        W_Ti = math.sqrt(dt) * Zi.sum(axis=1)
        step_gross_i = 1.0 + pi_star * (Gi - 1.0)
        lw_disc_i = np.log(np.clip(step_gross_i, 1e-300, None)).sum(axis=1)
        lw_cont_i = (pi_star * mu - 0.5 * pi_star**2 * sigma**2) * T + pi_star * sigma * W_Ti
        gap_indep_mean = float(np.mean(lw_disc_i - lw_cont_i))
        # O(1) reference quantity: mean log-wealth of the discrete log-optimal.
        mean_logwealth_anti = float(np.mean(log_wealth_disc["logopt_disc"]))
        mean_logwealth_indep = float(
            np.mean(np.log(np.clip(1.0 + pi_hat_disc * (Gi - 1.0), 1e-300, None)).sum(axis=1))
        )
        denom = max(abs(mean_logwealth_indep), 1e-6)
        anti_bias = float(abs(mean_logwealth_anti - mean_logwealth_indep) / denom)

        measurements = {
            "T": T,
            "dt": dt,
            "n_steps": int(n_steps),
            "n_paths_effective": int(b_eff),
            "n_paths_requested": int(cfg.n_paths),
            "paths_capped_for_memory": bool(paths_capped),
            "pi_star": float(pi_star),  # continuous-time Kelly fraction
            "pi_hat_disc": float(pi_hat_disc),  # discrete log-optimal (numeraire X*)
            "pi_fraction_gap": float(abs(pi_hat_disc - pi_star)),  # O(dt) fraction shift
            # --- HEADLINE Merton correction: exact deterministic growth-rate gap ---
            "g_cont_rate": float(g_cont_rate),  # continuous Kelly growth rate per yr
            "g_disc_per_step": float(g_disc_per_step),  # exact discrete per-step growth
            "g_disc_rate": float(g_disc_per_step / dt),  # discrete growth per yr
            "growth_rate_gap": float(growth_rate_gap),  # g_cont - g_disc/dt; O(dt), >= 0
            # --- Secondary diagnostic: coupled MC log-wealth gap (near noise floor) ---
            "merton_gap_mean": gap_mean,  # E[log X^disc(pi*)] - E[log X^cont(pi*)]
            "merton_gap_ci_lo": float(gap_lo),
            "merton_gap_ci_hi": float(gap_hi),
            "merton_gap_se": float(gap_se),  # standard error of the mean, unit level
            "merton_gap_n_units": gap_iv["n_units"],
            "merton_gap_ci_unit": gap_iv["ci_unit"],
            "merton_gap_exact": gap_exact,  # exact mean by quadrature; None at the quarterly step
            "merton_gap_z": gap_z,  # (mean - exact) / se
            "merton_gap_indep_mean": gap_indep_mean,
            # Antithetic-VR cross-check on the O(1) mean log-wealth of X*.
            "mean_logwealth_antithetic": mean_logwealth_anti,
            "mean_logwealth_independent": mean_logwealth_indep,
            "antithetic_rel_bias": anti_bias,  # rel diff of E[log X*] anti vs indep
            "numeraire": numeraire,
            "per_strategy": per_strategy,
        }
        # Trajectory slice: a small set of cumulative wealth trajectories at the
        # (T=1, dt=1/252) cell, emitted only for that cell, so a trajectory figure
        # can be drawn from the stored result alone.
        traj_slice = None
        if abs(T - 1.0) < 1e-12 and abs(dt - 1.0 / 252.0) < 1e-9:
            traj_slice = _trajectory_slice(G, W_T, strategies, cfg, T, dt)

        return {
            "cell_id": cid,
            "config": {
                "T": T,
                "dt": dt,
                "n_steps": int(n_steps),
                "n_paths": int(cfg.n_paths),
                "antithetic": bool(cfg.antithetic),
                "mu": mu,
                "sigma": sigma,
                "r_free": cfg.r_free,
                "seed": int(cell_seed),
            },
            "measurements": measurements,
            "trajectory_slice": traj_slice,
            "wall_s": float(time.time() - t0),
            "exit_status": "ok",
        }
    except Exception as e:  # pragma: no cover
        return {
            "cell_id": cid,
            "config": {"T": T, "dt": dt},
            "measurements": {},
            "wall_s": float(time.time() - t0),
            "exit_status": "failed",
            "exit_reason": repr(e),
        }


def _trajectory_slice(
    G: np.ndarray,
    W_T: np.ndarray,
    strategies: dict[str, float],
    cfg: RunConfig,
    T: float,
    dt: float,
    n_show: int = 200,
) -> dict:
    """Cumulative log-wealth trajectories + empirical 95% band per strategy.

    Uses the first ``n_show`` paths of the shared block for the spaghetti
    band; reports per-step mean and [2.5, 97.5] percentile envelope of
    cumulative log-wealth per strategy, on a coarse step grid.
    """
    n_steps = G.shape[1]
    Gm1 = G[: min(n_show, G.shape[0])] - 1.0
    # Coarse step grid for the envelope (cap ~120 points).
    n_grid = min(n_steps, 120)
    grid = np.unique(np.linspace(1, n_steps, n_grid, dtype=int))
    out: dict[str, dict] = {}
    for name, pi in strategies.items():
        step_log = np.log(np.clip(1.0 + pi * Gm1, 1e-300, None))  # (n_show, N)
        cum = np.cumsum(step_log, axis=1)  # cumulative log-wealth
        sub = cum[:, grid - 1]  # (n_show, n_grid)
        out[name] = {
            "steps": grid.tolist(),
            "mean": np.mean(sub, axis=0).tolist(),
            "p2_5": np.percentile(sub, 2.5, axis=0).tolist(),
            "p97_5": np.percentile(sub, 97.5, axis=0).tolist(),
        }
    return {"T": T, "dt": dt, "n_show": int(min(n_show, G.shape[0])), "per_strategy": out}


def _gamma_of_strategy(name: str, cfg: RunConfig) -> float | None:
    # Only the CRRA-gamma competitors carry a single RRA gamma used by the
    # |1-gamma| scaling fit. logopt_disc / kelly_cont are gamma=1 (log) and
    # buyhold has no single RRA gamma -- all return None so the scaling fit
    # (which filters None and gamma==1) excludes them.
    if name.startswith("crra_"):
        return float(name.split("_", 1)[1])
    return None


# --------------------------------------------------------------------------- #
# BCa bootstrap (vendored; no scipy dependency).                              #
# --------------------------------------------------------------------------- #


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    p = max(min(p, 1.0 - 1e-12), 1e-12)
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]
    plow = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


# Bootstrap replicates drawn per chunk. A chunk holds this many rows of ``n`` resampling
# indices and the values they select, so memory stays near 16 * _BOOT_CHUNK_REPS * n bytes.
_BOOT_CHUNK_REPS: int = 50


def _resampling_units(values: np.ndarray, antithetic: bool) -> np.ndarray:
    r"""Per-path values -> one value per independent resampling unit.

    ``_normal_block`` stores an antithetic pair as rows ``i`` and ``i + B/2``, and the two
    paths of a pair are dependent. The unit of a bootstrap or of a standard error is therefore
    the pair, with value ``0.5 * (v[:B//2] + v[B//2:])``. The mean over pairs equals the mean
    over paths. Without antithetic sampling the paths are the units and ``values`` is returned
    unchanged.
    """
    v = np.asarray(values, dtype=np.float64)
    if not antithetic:
        return v
    if v.ndim != 1 or v.size % 2 != 0:
        msg = f"antithetic pair values need a 1-D array of even length; got shape {v.shape}"
        raise ValueError(msg)
    half = v.size // 2
    return 0.5 * (v[:half] + v[half:])


def _bca_acceleration(units: np.ndarray) -> float:
    r"""BCa acceleration of the mean, from all units, in closed form.

    For the mean the leave-one-out estimates are ``(n xbar - x_i)/(n - 1)``, so the jackknife
    acceleration ``sum(d^3) / (6 sum(d^2)^{3/2})`` with ``d = jk_mean - jk_i`` reduces to
    ``sum((x - xbar)^3) / (6 sum((x - xbar)^2)^{3/2})``.
    """
    d = np.asarray(units, dtype=np.float64) - float(np.mean(units))
    den = 6.0 * float(np.sum(d * d)) ** 1.5
    return float(np.sum(d * d * d)) / den if den > 0.0 else 0.0


def bca_bootstrap_mean(
    samples: np.ndarray,
    *,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """BCa 95% CI and standard error of the mean of ``samples``.

    ``samples`` holds one value per independent resampling unit (see ``_resampling_units``).
    Each replicate resamples all ``n`` units with replacement, so the interval is that of the
    ``n``-unit mean. Returns ``(point, lo, hi, se)`` with ``se = std(samples, ddof=1)/sqrt(n)``.
    Degenerate (all-equal) -> ``(pt, pt, pt, 0.0)``.
    """
    x = np.asarray(samples, dtype=np.float64)
    point = float(np.mean(x))
    n = x.size
    if n < 5:
        return point, float("nan"), float("nan"), float("nan")
    if float(np.ptp(x)) == 0.0:
        # Exactly-constant sample (e.g. the benchmark's own ratio == 1).
        return point, point, point, 0.0
    se = float(np.std(x, ddof=1) / math.sqrt(n))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        reps = min(_BOOT_CHUNK_REPS, n_boot - done)
        idx = rng.integers(0, n, size=(reps, n))
        boots[done : done + reps] = x[idx].mean(axis=1)
        done += reps
    z0 = _norm_ppf((boots < point).mean() + 0.5 * (boots == point).mean())
    a_hat = _bca_acceleration(x)
    z_lo = _norm_ppf(alpha / 2)
    z_hi = _norm_ppf(1.0 - alpha / 2)
    p_lo = _norm_cdf(z0 + (z0 + z_lo) / (1.0 - a_hat * (z0 + z_lo)))
    p_hi = _norm_cdf(z0 + (z0 + z_hi) / (1.0 - a_hat * (z0 + z_hi)))
    sorted_b = np.sort(boots)
    return (
        point,
        float(sorted_b[int(p_lo * (n_boot - 1))]),
        float(sorted_b[int(p_hi * (n_boot - 1))]),
        se,
    )


def _mean_interval(values: np.ndarray, *, antithetic: bool, n_boot: int, seed: int) -> dict:
    """BCa interval and standard error of the mean of per-path ``values``, at the unit level.

    The point estimate stays the caller's mean over paths. ``ci_unit`` names the resampling unit.
    """
    units = _resampling_units(values, antithetic)
    _, lo, hi, se = bca_bootstrap_mean(units, n_boot=n_boot, seed=seed)
    return {
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "se": float(se),
        "n_units": int(units.size),
        "ci_unit": "antithetic_pair" if antithetic else "path",
    }


def _ols_loglog_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """OLS fit of log10(y) = slope*log10(x) + intercept; returns (slope, intercept, r2).

    ``x`` and ``y`` must be strictly positive. Used for the O(Delta t) slope.
    """
    lx = np.log10(x)
    ly = np.log10(y)
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    slope, intercept = float(coef[0]), float(coef[1])
    pred = A @ coef
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return slope, intercept, r2


# --------------------------------------------------------------------------- #
# Grid + indices.                                                             #
# --------------------------------------------------------------------------- #


def cell_id_for(T: float, dt: float) -> str:
    """Deterministic cell id from the cell's config."""
    return f"T{T:g}_dt{dt:.6g}"


def _dt_index(cfg: RunConfig, dt: float) -> int:
    for i, d in enumerate(cfg.dts):
        if abs(d - dt) < 1e-15:
            return i
    return 0


def _T_index(cfg: RunConfig, T: float) -> int:
    for i, t in enumerate(cfg.horizons):
        if abs(t - T) < 1e-12:
            return i
    return 0


def build_grid(cfg: RunConfig) -> list[dict]:
    """One cell per (T, dt), skipping cells whose N=T/dt exceeds max_steps."""
    grid: list[dict] = []
    for T in cfg.horizons:
        for dt in cfg.dts:
            n_steps = int(round(T / dt))
            if n_steps < 1 or n_steps > cfg.max_steps:
                continue
            grid.append(
                {
                    "cell_id": cell_id_for(T, dt),
                    "T": float(T),
                    "dt": float(dt),
                    "cfg": _cfg_to_dict(cfg),
                }
            )
    return grid


def _cfg_to_dict(cfg: RunConfig) -> dict:
    out: dict = {}
    for k, val in cfg.__dict__.items():
        if isinstance(val, (str, int, float, bool, type(None))):
            out[k] = val
        elif isinstance(val, tuple):
            out[k] = list(val)
    return out


# --------------------------------------------------------------------------- #
# Aggregation.                                                                #
# --------------------------------------------------------------------------- #

# The quarterly step. Its benchmark is the capped fraction; at every other step of the grid the
# benchmark is the root of the first-order condition (the resolved steps).
QUARTERLY_DT: float = 1.0 / 4.0


def _ratio_check_block(rows: list[tuple[str, str, dict]]) -> dict:
    """Interval counts over ``(cell_id, strategy, numeraire record)`` competitor checks.

    The comparisons with 1 are exact. ``dominance_ok`` allows a lower bound up to 1e-9 above 1.
    That allowance is far below one standard error for most checks, but for the continuous-Kelly
    competitor at the two finest steps it is 0.5 to 33 pair-level standard errors, so the flag is
    much less sensitive there than the interval. ``n_dominance_ok_false`` counts the flag in the
    same subset, and the two counts can differ.
    """
    scored = [
        (abs(nd["z_vs_one"]), cid, name, nd["z_vs_one"])
        for cid, name, nd in rows
        if nd.get("z_vs_one") is not None
    ]
    top = max(scored, key=lambda t: t[0]) if scored else None
    return {
        "n_checks": len(rows),
        "n_ci_above_one": sum(1 for _, _, nd in rows if nd["ci_lo"] > 1.0),
        "n_ci_below_one": sum(1 for _, _, nd in rows if nd["ci_hi"] < 1.0),
        "n_dominance_ok_false": sum(1 for _, _, nd in rows if not nd.get("dominance_ok", True)),
        "max_abs_z_vs_one": float(top[0]) if top else None,
        "max_abs_z_vs_one_signed": float(top[3]) if top else None,
        "max_abs_z_vs_one_cell": top[1] if top else None,
        "max_abs_z_vs_one_strategy": top[2] if top else None,
    }


def _interval_summary(ok: list[dict]) -> dict:
    """Counts of the saved intervals, split by step size, and the coupled gap against its exact mean.

    Ratio checks exclude the benchmark's own ratio. They are split into the resolved steps (all
    but the quarterly one) and the quarterly step, each also restricted to the off-optimal
    competitors (CRRA and buy-and-hold). The six competitors of a cell share its paths, so the
    checks within a cell are dependent. No count is corrected for multiplicity.
    """
    resolved: list[tuple[str, str, dict]] = []
    quarterly: list[tuple[str, str, dict]] = []
    for c in ok:
        m = c["measurements"]
        bucket = quarterly if abs(m["dt"] - QUARTERLY_DT) < 1e-12 else resolved
        for name, nd in m["numeraire"].items():
            if not nd.get("is_benchmark"):
                bucket.append((c["cell_id"], name, nd))

    def _off_optimal(rows: list[tuple[str, str, dict]]) -> list[tuple[str, str, dict]]:
        return [r for r in rows if r[1].startswith("crra_") or r[1] == "buyhold"]

    n_excl_zero = n_with_exact = n_excl_exact = 0
    gap_z: list[tuple[float, str, float]] = []
    for c in ok:
        m = c["measurements"]
        lo, hi = m["merton_gap_ci_lo"], m["merton_gap_ci_hi"]
        if lo > 0.0 or hi < 0.0:
            n_excl_zero += 1
        exact = m.get("merton_gap_exact")
        if exact is not None:
            n_with_exact += 1
            if lo > exact or hi < exact:
                n_excl_exact += 1
        z = m.get("merton_gap_z")
        if z is not None:
            gap_z.append((abs(z), c["cell_id"], z))
    gap_top = max(gap_z, key=lambda t: t[0]) if gap_z else None
    return {
        "ci_unit": ok[0]["measurements"].get("merton_gap_ci_unit") if ok else None,
        "quarterly_dt": QUARTERLY_DT,
        "resolved_steps": {
            "all_competitors": _ratio_check_block(resolved),
            "off_optimal_competitors": _ratio_check_block(_off_optimal(resolved)),
        },
        "quarterly_step": {
            "all_competitors": _ratio_check_block(quarterly),
            "off_optimal_competitors": _ratio_check_block(_off_optimal(quarterly)),
        },
        "coupled_gap": {
            "n_cells": len(ok),
            "n_ci_excluding_zero": n_excl_zero,
            "n_cells_with_exact_mean": n_with_exact,
            "n_ci_excluding_exact_mean": n_excl_exact,
            "max_abs_z": float(gap_top[0]) if gap_top else None,
            "max_abs_z_signed": float(gap_top[2]) if gap_top else None,
            "max_abs_z_cell": gap_top[1] if gap_top else None,
            "sum_z_squared": float(sum(z * z for _, _, z in gap_z)),
            "n_z_terms": len(gap_z),
        },
    }


def aggregate(cells: list[dict], cfg: RunConfig) -> dict:
    """Reduce the per-cell dicts to the summary and its verdicts."""
    ok = [c for c in cells if c.get("exit_status") == "ok"]

    # --- (1) Numeraire dominance verdict across every (cell, competitor). ---
    # The benchmark X* (logopt_disc) ratio is exactly 1 (equality case). A
    # competitor violates dominance only if its mean ratio is SIGNIFICANTLY
    # above 1, i.e. its BCa lower bound exceeds 1 (the estimator is unbiased,
    # so point estimates scatter around the true value).
    # Coarse-dt threshold: cells with dt above this were named before the run as "too
    # coarse to see the asymptotic regime" (monthly/quarterly). The true value
    # is 1 wherever the benchmark is the root of the first-order condition, up
    # to the clipping noted in the module docstring (item 1). At
    # the quarterly step the benchmark is the capped fraction, and a competitor
    # that holds more than the cap has a true expected ratio above 1
    # (continuous Kelly: 1.000772 at T = 5). An interval above 1 there reflects
    # that excess; it is not an edge artifact. We tag each
    # violation with its regime and report an ASYMPTOTIC dominance verdict.
    ASYMPTOTIC_DT_MAX = 1.0 / 52.0 + 1e-9  # five steps per trading day, daily and weekly (exclude monthly/quarterly)
    dominance_violations: list[dict] = []
    logopt_self_ratio_max_dev = 0.0
    n_competitor_checks = 0
    for c in ok:
        cell_dt = c["measurements"]["dt"]
        is_coarse = cell_dt > ASYMPTOTIC_DT_MAX
        for name, nd in c["measurements"]["numeraire"].items():
            if nd.get("is_benchmark"):
                logopt_self_ratio_max_dev = max(
                    logopt_self_ratio_max_dev, abs(nd["mean_ratio"] - 1.0)
                )
                continue
            n_competitor_checks += 1
            if not nd["dominance_ok"]:
                dominance_violations.append(
                    {
                        "cell": c["cell_id"],
                        "strategy": name,
                        "dt": cell_dt,
                        "coarse_regime": bool(is_coarse),
                        "mean_ratio": nd["mean_ratio"],
                        "ci_lo": nd["ci_lo"],
                        "ci_hi": nd["ci_hi"],
                        # How far the CI lower bound exceeds 1 (the violation magnitude).
                        "ci_lo_excess_over_1": float(nd["ci_lo"] - 1.0),
                    }
                )
    # Full-grid verdict (every cell) and asymptotic-regime verdict (excluding the
    # monthly/quarterly coarse cells).
    asym_violations = [v for v in dominance_violations if not v["coarse_regime"]]
    # These flags and each ``dominance_ok`` are per-check verdicts, uncorrected for multiplicity.
    numeraire_dominance_holds = len(asym_violations) == 0
    numeraire_dominance_holds_full_grid = len(dominance_violations) == 0

    # --- (2) Merton correction: log-log slope of the EXACT growth-rate gap. ---
    # growth_rate_gap = g_cont - g_disc(dt)/dt is deterministic (Gauss-Hermite,
    # no MC noise) and T-independent (a rate per unit time), so we fit it ONCE over
    # the dt axis. The asymptotic O(dt) prediction holds for small dt; the
    # monthly/quarterly steps are too coarse to see the asymptotic regime, so the
    # headline slope is fit on the asymptotic cells
    # (dt <= ASYMPTOTIC_DT_MAX, defined above) and the coarse cells are
    # reported separately.
    # The growth-rate gap is T-independent; collapse to unique dt values.
    by_dt: dict[float, float] = {}
    pi_gap_by_dt: dict[float, float] = {}
    for c in ok:
        m = c["measurements"]
        by_dt[m["dt"]] = m["growth_rate_gap"]
        pi_gap_by_dt[m["dt"]] = m["pi_fraction_gap"]
    dt_arr = np.array(sorted(by_dt), dtype=np.float64)
    grg = np.array([by_dt[d] for d in dt_arr], dtype=np.float64)
    pgap = np.array([pi_gap_by_dt[d] for d in dt_arr], dtype=np.float64)

    asym = (dt_arr <= ASYMPTOTIC_DT_MAX) & (grg > 0)
    growth_slope = growth_r2 = float("nan")
    if asym.sum() >= 2:
        growth_slope, _, growth_r2 = _ols_loglog_slope(dt_arr[asym], grg[asym])
    # Companion slope: the discrete-vs-continuous fraction gap |pi_hat - pi*|.
    pgap_asym = (dt_arr <= ASYMPTOTIC_DT_MAX) & (pgap > 0)
    pi_gap_slope = float("nan")
    if pgap_asym.sum() >= 2:
        pi_gap_slope, _, _ = _ols_loglog_slope(dt_arr[pgap_asym], pgap[pgap_asym])

    merton_growth = {
        "g_cont_rate": float(ok[0]["measurements"]["g_cont_rate"]) if ok else float("nan"),
        "dts": dt_arr.tolist(),
        "growth_rate_gaps": grg.tolist(),
        "pi_fraction_gaps": pgap.tolist(),
        "asymptotic_dt_max": ASYMPTOTIC_DT_MAX,
        "n_asymptotic_cells": int(asym.sum()),
        "slope": growth_slope,
        "r2": growth_r2,
        "slope_in_O_dt_band": bool(abs(growth_slope - 1.0) <= 0.15)
        if not math.isnan(growth_slope)
        else False,
        "pi_fraction_gap_slope": pi_gap_slope,
    }

    # Secondary diagnostic: the coupled MC log-wealth gap (near MC noise floor
    # because common random numbers cancel the leading term). No slope is
    # fitted to it. Its mean and interval are recorded per horizon, and it is
    # NOT the headline; interval_summary sets it against its exact mean.
    merton_slope_by_T: dict[str, dict] = {}
    for T in cfg.horizons:
        cells_T = sorted(
            (c for c in ok if abs(c["measurements"]["T"] - T) < 1e-12),
            key=lambda c: c["measurements"]["dt"],
        )
        if len(cells_T) < 2:
            continue
        dts = np.array([c["measurements"]["dt"] for c in cells_T], dtype=np.float64)
        gaps = np.array(
            [abs(c["measurements"]["merton_gap_mean"]) for c in cells_T], dtype=np.float64
        )
        merton_slope_by_T[f"T{T:g}"] = {
            "dts": dts.tolist(),
            "abs_coupled_gaps": gaps.tolist(),
            "signed_coupled_gaps": [c["measurements"]["merton_gap_mean"] for c in cells_T],
            "ci_los": [c["measurements"]["merton_gap_ci_lo"] for c in cells_T],
            "ci_his": [c["measurements"]["merton_gap_ci_hi"] for c in cells_T],
        }
    all_gap = np.array([abs(c["measurements"]["merton_gap_mean"]) for c in ok], dtype=np.float64)
    coupled_gap_max = float(all_gap.max()) if all_gap.size else float("nan")

    # --- (3) CRRA numeraire-excess fits, per horizon T, kept as recorded. ---
    # At the finest step, which these fits use, the numeraire excess
    # 1 - E[X^(gamma)/X*] of a constant fraction is exactly 0 in expectation
    # (module docstring, items 1 and 3), so the fitted values are Monte-Carlo
    # noise. To leading order the mean of an antithetic pair leaves a noise term
    # proportional to (pi_gamma - pi*)^2 times a factor shared by the strategies
    # of a cell, so a fit over the positive excesses returns a slope near 2 with
    # no law behind it. The quadratic law holds for the growth-rate cost. The
    # fits use the fraction deviation |pi_gamma - pi*| as abscissa (PRIMARY) and
    # also |1-gamma|. Because pi_gamma = (mu-r)/(gamma sigma^2), the fraction
    # deviation |pi_gamma - pi*| = pi* |1/gamma - 1| is NOT proportional to
    # |1-gamma| -- so the fit against the |1-gamma| abscissa is recorded as
    # SECONDARY (it can even give a negative slope, because gamma=0.5 over-levers
    # more than gamma=2 under-levers).
    pi_star_val = cfg.kelly_fraction
    crra_slope_by_T: dict[str, dict] = {}
    for T in cfg.horizons:
        cells_T = [c for c in ok if abs(c["measurements"]["T"] - T) < 1e-12]
        if not cells_T:
            continue
        cell_fine = min(cells_T, key=lambda c: c["measurements"]["dt"])
        nd = cell_fine["measurements"]["numeraire"]
        frac_dev, abs_one_minus_g, excesses = [], [], []
        for name, d in nd.items():
            g = d.get("gamma")
            if g is None or abs(g - 1.0) < 1e-12:
                continue  # skip log itself
            exc = d["numeraire_excess"]
            if exc > 0:
                frac_dev.append(abs(cfg.merton_fraction(g) - pi_star_val))
                abs_one_minus_g.append(abs(1.0 - g))
                excesses.append(exc)
        if len(frac_dev) >= 2:
            fd = np.array(frac_dev, dtype=np.float64)
            gx = np.array(abs_one_minus_g, dtype=np.float64)
            ex = np.array(excesses, dtype=np.float64)
            ofd = np.argsort(fd)
            og = np.argsort(gx)
            slope_fd, _, r2_fd = _ols_loglog_slope(fd[ofd], ex[ofd])
            slope_g, _, r2_g = _ols_loglog_slope(gx[og], ex[og])
            crra_slope_by_T[f"T{T:g}"] = {
                "dt_used": cell_fine["measurements"]["dt"],
                # PRIMARY: excess vs fraction deviation |pi_gamma - pi*| (slope ~ 2).
                "frac_dev_slope": slope_fd,
                "frac_dev_r2": r2_fd,
                "frac_deviation": fd[ofd].tolist(),
                "frac_dev_excess": ex[ofd].tolist(),
                "frac_dev_slope_near_two": bool(abs(slope_fd - 2.0) <= 0.35),
                # SECONDARY: excess vs |1-gamma| (the axis named before the run).
                "slope": slope_g,
                "r2": r2_g,
                "abs_one_minus_gamma": gx[og].tolist(),
                "numeraire_excess": ex[og].tolist(),
                "slope_near_one": bool(abs(slope_g - 1.0) <= 0.30),
                "slope_near_two": bool(abs(slope_g - 2.0) <= 0.30),
            }

    # Pooled slopes across horizons.
    fd_slopes = [v["frac_dev_slope"] for v in crra_slope_by_T.values()]
    g_slopes = [v["slope"] for v in crra_slope_by_T.values()]
    crra_frac_dev_pooled_slope = float(np.mean(fd_slopes)) if fd_slopes else float("nan")
    crra_pooled_slope = float(np.mean(g_slopes)) if g_slopes else float("nan")

    # --- Antithetic-bias scan. ---
    max_anti_bias = max(
        (c["measurements"]["antithetic_rel_bias"] for c in ok),
        default=0.0,
    )

    # Numeraire table (per cell, per strategy) for the fragment.
    numeraire_table: dict[str, dict] = {}
    for c in ok:
        numeraire_table[c["cell_id"]] = {
            name: {
                "mean_ratio": nd["mean_ratio"],
                "ci_lo": nd["ci_lo"],
                "ci_hi": nd["ci_hi"],
                "numeraire_excess": nd["numeraire_excess"],
                "dominance_ok": nd["dominance_ok"],
                "gamma": nd["gamma"],
            }
            for name, nd in c["measurements"]["numeraire"].items()
        }

    return {
        "config": _cfg_to_dict(cfg),
        "kelly_fraction": cfg.kelly_fraction,
        # Headline dominance verdict = asymptotic-regime (excludes the monthly and
        # quarterly cells; at the quarterly step a competitor that holds more than
        # the capped benchmark has a true expected ratio above 1).
        "numeraire_dominance_holds": numeraire_dominance_holds,
        "numeraire_dominance_holds_full_grid": numeraire_dominance_holds_full_grid,
        "numeraire_dominance_violations": dominance_violations,
        "numeraire_dominance_violations_asymptotic": asym_violations,
        "numeraire_competitor_checks": n_competitor_checks,
        "logopt_self_ratio_max_abs_dev_from_1": logopt_self_ratio_max_dev,
        "merton_correction": {
            # HEADLINE: exact deterministic growth-rate gap slope (clean O(dt)).
            "growth_rate_gap": merton_growth,
            # SECONDARY: coupled MC log-wealth gap (near MC noise floor).
            "coupled_logwealth_gap": {
                "by_horizon": merton_slope_by_T,
                "max_abs_gap": coupled_gap_max,
                "note": (
                    "Coupled (common-random-number) discrete-vs-continuous "
                    "log-wealth gap at pi*; leading term cancels so this sits "
                    "near the Monte-Carlo noise floor. The clean O(dt) signal "
                    "is the deterministic growth-rate gap above."
                ),
            },
        },
        "crra_numeraire_excess": {
            # PRIMARY: excess vs fraction deviation |pi_gamma - pi*| (slope ~ 2).
            "frac_dev_pooled_slope": crra_frac_dev_pooled_slope,
            "frac_dev_pooled_slope_near_two": bool(abs(crra_frac_dev_pooled_slope - 2.0) <= 0.35)
            if not math.isnan(crra_frac_dev_pooled_slope)
            else False,
            # SECONDARY: excess vs |1-gamma| (the axis named before the run; can be
            # negative because pi_gamma = pi* / gamma is not linear in (1-gamma)).
            "pooled_slope": crra_pooled_slope,
            "pooled_slope_near_one": bool(abs(crra_pooled_slope - 1.0) <= 0.30)
            if not math.isnan(crra_pooled_slope)
            else False,
            "pooled_slope_near_two": bool(abs(crra_pooled_slope - 2.0) <= 0.30)
            if not math.isnan(crra_pooled_slope)
            else False,
            "by_horizon": crra_slope_by_T,
        },
        "antithetic_max_rel_bias": max_anti_bias,
        "interval_summary": _interval_summary(ok),
        "numeraire_table": numeraire_table,
    }


# --------------------------------------------------------------------------- #
# Pipeline + entrypoints.                                                     #
# --------------------------------------------------------------------------- #


def run_pipeline(cfg: RunConfig) -> dict:
    """Run all cells sequentially and return the results of record (no I/O)."""
    grid = build_grid(cfg)
    cells = [run_one_cell(spec) for spec in grid]
    summary = aggregate(cells, cfg)
    summary["wall_s_total"] = sum(c.get("wall_s", 0.0) for c in cells)
    # The full per-cell measurements (config + measurements) plus the aggregate
    # verdicts, so every reported number re-derives without a re-run. The
    # trajectory slice lives on its single cell.
    return {
        "config": _cfg_to_dict(cfg),
        "kelly_fraction": cfg.kelly_fraction,
        "results": [
            {
                "cell_id": c["cell_id"],
                "config": c.get("config", {}),
                "measurements": c.get("measurements", {}),
                "trajectory_slice": c.get("trajectory_slice"),
                "wall_s": c.get("wall_s"),
                "exit_status": c.get("exit_status"),
            }
            for c in cells
        ],
        "verdicts": {
            k: summary[k]
            for k in (
                "numeraire_dominance_holds",
                "numeraire_dominance_holds_full_grid",
                "numeraire_dominance_violations",
                "numeraire_dominance_violations_asymptotic",
                "numeraire_competitor_checks",
                "logopt_self_ratio_max_abs_dev_from_1",
                "merton_correction",
                "crra_numeraire_excess",
                "antithetic_max_rel_bias",
                "interval_summary",
            )
        },
        "wall_s_total": summary["wall_s_total"],
    }


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(e) for e in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, (bool, str, int, float, type(None))):
        return x
    return str(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "set-and-forget-reproduce",
                    help="where the results are written; never results/")
    ap.add_argument("--smoke", action="store_true", help="a reduced grid, for a quick check")
    args = ap.parse_args()
    cfg = RunConfig.smoke() if args.smoke else RunConfig()
    results = run_pipeline(cfg)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{NAME}{'_smoke' if args.smoke else ''}"
    out = args.out_dir / f"{stem}.json"
    out.write_text(json.dumps(_jsonable(results), indent=2, default=float))
    quad = args.out_dir / "merton_finite_step_quadrature.json"
    quad.write_text(json.dumps(_jsonable(quadrature_table()), indent=2, default=float) + "\n")
    failed = [c["cell_id"] for c in results["results"] if c.get("exit_status") != "ok"]
    keys = ("numeraire_dominance_holds", "numeraire_dominance_holds_full_grid",
            "numeraire_competitor_checks", "interval_summary")
    print(json.dumps(_jsonable({k: results["verdicts"].get(k) for k in keys}), indent=2, default=float)[:3500])
    print(f"wall time over cells {results['wall_s_total']:.1f} s; wrote {out} and {quad}")
    if failed:
        raise SystemExit(f"FAILED cells ({len(failed)}): {failed}")


if __name__ == "__main__":
    main()
