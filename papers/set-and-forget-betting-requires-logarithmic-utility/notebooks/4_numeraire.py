# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # The numéraire property: geometric Brownian motion, one-minute FX bars, and betting baselines from the literature
#
# Three studies of the log-optimal process as the numéraire, $\mathbb E[X/X^\star]\le1$ for every admissible $X$.
# The first two estimate this ratio; the third compares the anytime power of the log-optimal $e$-process with betting
# baselines from the literature.
#
# 1. **The finite-step Merton correction on GBM** ($\mu=0.05$, $\sigma=0.2$, $r=0$): Monte-Carlo ratios
#    $\mathbb E[X_T/X^\star_T]$ for constant-fraction competitors, and a deterministic Gauss-Hermite quadrature of the
#    discrete log-optimal growth. Inputs `../results/merton_finite_step_gbm.json` and
#    `../results/merton_finite_step_quadrature.json`.
# 2. **One-minute FX bars** (four pairs, 2023): in-sample relative wealth of CRRA comparators and buy-and-hold, and
#    out-of-sample relative wealth of CRRA comparators, an adaptive numéraire and buy-and-hold. Inputs
#    `../results/numeraire_dominance_fx_bars.json` and the per-cell rows
#    `../results/numeraire_dominance_fx_bars_cells.json`.
# 3. **Betting baselines from the literature** under a paired-difference composite null on four endpoints from two
#    randomized trials and the Criteo pool of randomized advertising tests. Inputs
#    `../results/numeraire_bakeoff.json` with its per-cell rows `../results/numeraire_bakeoff_cells.json`, the
#    validation of the baselines
#    (`../results/betting_baselines_validation.json`, written by `../reproduce/betting_baselines.py`) and the
#    betting-fraction arm of the CRRA sweep (`../results/crra_gamma_sweep.json`).
#
# Several printed numbers are deterministic functions of the study's parameters rather than stored values: the ruin
# probability of a lognormal step, the quadrature at the quarterly step, the chance counts of intervals, and the
# detectable difference of a fixed-sample paired test at 80% power, with the pairs it needs. Each is computed below.
#
# The figures go to `../figures/` and the numbers to `../results/numbers_numeraire.json`. Run it from this directory.

# %% [markdown]
# Before the first run, install the pinned packages from this folder: `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy import stats

import numeraire_plots as npl
from reported import Reported, ceil_to, floor_to

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def load(name: str):
    return json.loads((RES / name).read_text())


gbm = load("merton_finite_step_gbm.json")
quad = load("merton_finite_step_quadrature.json")
fx = load("numeraire_dominance_fx_bars.json")
fx_cells = load("numeraire_dominance_fx_bars_cells.json")["cells"]
bake = load("numeraire_bakeoff.json")
bake_cells = {c["cell_id"]: c for c in load("numeraire_bakeoff_cells.json")["cells"]}
valid = load("betting_baselines_validation.json")
sweep = load("crra_gamma_sweep.json")
N = Reported()
GBM = "numeraire-merton-correction-gbm"
FX = "numeraire-dominance-hf-tick"
BO = "numeraire-bakeoff"
MAIN = "log_anytime"

# %% [markdown]
# ## 1. GBM: the figure and the setting

# %%
npl.draw_merton_cost(gbm, FIG / "merton_finite_step_cost.pdf")
cfg = gbm["config"]
mu, sigma, dts = cfg["mu"], cfg["sigma"], cfg["dts"]
pi_star = gbm["kelly_fraction"]
assert abs(pi_star - (mu - cfg["r_free"]) / sigma ** 2) < 1e-12
rhos = cfg["gammas"]  # the CRRA investors, by relative risk aversion rho; fraction pi*/rho
cells = gbm["results"]
assert all(c["exit_status"] == "ok" for c in cells)
quarterly = max(dts)
resolved = [c for c in cells if c["measurements"]["dt"] < quarterly]

N.put(GBM, "mu", mu, at=["dW_t)$ with $\\mu =", "on GBM ($\\mu ="])
N.put(GBM, "sigma", sigma, at=["$\\mu = 0.05$, $\\sigma ="])
N.put(GBM, "kelly_fraction", pi_star, at=["= (\\mu - r)/\\sigma^{2} =", "probability. At $\\pi=",
                                         "Kelly $\\pi^{*} ="])
N.put(GBM, "horizons", cfg["horizons"], at=["over horizons $T \\in \\{", "two at $T=",
                                           "continuous-Kelly fraction at $T="])
N.put(GBM, "risk_aversions", rhos,
      at=["risk aversion $\\rho\\in\\{", "aversion $\\rho\\in\\{0.25,", "$\\rho\\in\\{0.25,0.5,"])
N.put(GBM, "investor_rho_examples", [0.5, 0.25], at=["investor at $\\rho =", "the investor at $\\rho ="])
assert {0.5, 0.25} <= set(rhos)

# Ruin: at fraction pi a step ruins when G < 1 - 1/pi; under the lognormal step that has probability Phi(z).
ruin_g = 1 - 1 / pi_star
z = (math.log(ruin_g) - (mu - sigma ** 2 / 2) * quarterly) / (sigma * math.sqrt(quarterly))
ruin_p = float(stats.norm.cdf(z))
print(f"ruin threshold G < {ruin_g:.4f}; probability per quarterly step {ruin_p:.3e}")
N.put(GBM, "ruin_threshold", ruin_g, at="step return $G_k$ below $")
N.put(GBM, "ruin_fall", 1 - ruin_g, at="a fall of more than $")
N.put(GBM, "ruin_probability", ruin_p, at="with probability about $")
N.put(GBM, "ci_level", 0.95, at="two-sided $")

# %% [markdown]
# ## 2. Numéraire dominance on the resolved step sizes
#
# On every step size but the quarterly one, the benchmark fraction is the root of the discrete first-order
# condition, so every constant-fraction ratio has expectation exactly 1 under the quadrature law. With 96 intervals
# at the 95% level, about 2.4 lie on each side of 1 by chance.

# %%
comp = [(c["cell_id"], k, v) for c in resolved for k, v in c["measurements"]["numeraire"].items()
        if not v["is_benchmark"]]
assert len(comp) == 96
above = [(cid, k, v) for cid, k, v in comp if v["ci_lo"] > 1]
below = [(cid, k, v) for cid, k, v in comp if v["ci_hi"] < 1]
assert len(above) == 1 and len(below) == 5
(cid_up, k_up, v_up), = above
assert k_up == "kelly_cont"
N.put(GBM, "chance_count", len(comp) * 0.025, at="lie below $1$. About $")
N.put(GBM, "above_one_excess", v_up["mean_ratio"] - 1, at="estimate exceeds $1$ by $")
N.put(GBM, "above_one_z", v_up["z_vs_one"], at="$8.2\\times 10^{-10}$, or $")
off = [v for cid, k, v in comp if k.startswith(("crra_", "buyhold"))]
assert len(off) == 80 and sum(v["mean_ratio"] > 1 for v in off) == 40
N.put(GBM, "off_optimal_max_excess", max(v["mean_ratio"] - 1 for v in off), at="exceed $1$, by at most $")

# %% [markdown]
# ## 3. The quarterly step, by quadrature
#
# The 96-node Gauss-Hermite rule for the lognormal step. At the quarterly step the root of the first-order
# condition lies within $10^{-71}$ of the positivity bound set by the smallest node, so the computed benchmark stops
# just below that bound, where the condition is not yet met. The four smallest nodes lie in the ruin region of the
# root over the other 92 nodes. That root, the expected relative wealth of the two competitors that bet more than the
# capped benchmark and stay solvent on every sampled path (the continuous-Kelly fraction and twice it), and the
# growth-rate gap at that root follow from the same rule.

# %%
nodes, weights = hermegauss(96)
weights = weights / math.sqrt(2 * math.pi)


def step_returns(dt: float) -> np.ndarray:
    return np.exp((mu - 0.5 * sigma ** 2) * dt + sigma * math.sqrt(dt) * nodes)


gq = step_returns(quarterly)
keep = np.ones(96, bool)
keep[np.argsort(gq)[:4]] = False


def foc(pi: float) -> float:
    return float(np.sum(weights[keep] * (gq[keep] - 1) / (1 + pi * (gq[keep] - 1))))


lo, hi = 1.0, (1 / (1 - np.sort(gq)[4])) * (1 - 1e-12)
assert foc(lo) > 0 > foc(hi)
for _ in range(200):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if foc(mid) > 0 else (lo, mid)
root92 = 0.5 * (lo + hi)
capped = quad["rows"][-1]["pi_hat_disc"]
g_root = float(np.sum(weights[keep] * np.log(1 + root92 * (gq[keep] - 1))))
gap_root = quad["g_cont_rate"] - g_root / quarterly
n_steps = [round(t / quarterly) for t in cfg["horizons"]]


def relative_wealth(pi: float) -> list[float]:
    r = float(np.sum(weights * (1 + pi * (gq - 1)) / (1 + capped * (gq - 1))))
    return [r ** n - 1 for n in n_steps]


kelly_rel, levered_rel = relative_wealth(pi_star), relative_wealth(2 * pi_star)
print(f"capped benchmark {capped:.6f}; root over 92 nodes {root92:.6f}; quarterly gap at that root {gap_root:.3e}")
print("E[X/X*] - 1 at the quarterly step, by horizon: Kelly", kelly_rel, "| 2 pi*", levered_rel)
N.put(GBM, "capped_benchmark", capped, at=["just below that bound, at $", "that bet more than $",
                                          "caps its fraction at $", "the benchmark fraction at $"])
N.put(GBM, "root_92_nodes", root92, at=["but the four smallest, is $", "outside the ruin region, $",
                                       "$1.187$, below the root $"])
N.put(GBM, "kelly_relative_wealth_range", [min(kelly_rel), max(kelly_rel)],
      at=["$1$ at every horizon: by $", "by $7.7\\times 10^{-5}$ to $"])
N.put(GBM, "levered_relative_wealth_range", [min(levered_rel), max(levered_rel)],
      at=["fraction and by $", "by $1.6\\times 10^{-3}$ to $"])
N.put(GBM, "quarterly_gap_at_root", gap_root, at="growth-rate gap is $")
N.put(MAIN, "capped_benchmark_main", capped, at="just below that bound, at $")

# %% [markdown]
# ## 4. The order of the finite-step correction (table)
#
# The growth-rate gap per unit time $g_{\rm cont}-g_{\rm disc}(\Delta t)/\Delta t$, its ratio to $\Delta t$ and the
# fraction gap $|\pi_{\rm disc}-\pi^\star|$, from the quadrature. The notebook writes the table's `tabular`.

# %%
rows = quad["rows"]
res_rows = [r for r in rows if r["dt"] < quarterly]
ratios = [r["growth_rate_gap_over_dt"] for r in res_rows]
c_const = ratios[0]  # the finest step: the first-order constant
spread = (max(ratios) - min(ratios)) / min(ratios)
N.put(GBM, "g_cont", quad["g_cont_rate"], at="= \\mu^{2}/(2\\sigma^{2}) =")
N.put(GBM, "first_order_constant", c_const, at=["is constant at $c =", "ratio is constant at $"])
N.put(GBM, "first_order_spread", ceil_to(spread, 4), at=["10^{-5}$ to within $", "10^{-5}$, to within $"])
N.put(GBM, "gap_slope", quad["growth_rate_gap_slope"], at="finest steps gives slope $")
N.put(GBM, "gap_r2", quad["growth_rate_gap_r2"], at="$1.0000$ with $R^{2} =")
N.put(GBM, "fraction_gap_slope", quad["pi_fraction_gap_slope"], at="measurement (fitted slope $")


def tex_sci(x: float, digits: int = 2) -> str:
    e = math.floor(math.log10(abs(x)))
    m = x / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.{digits}f}\\times 10^{{{e}}}$"


labels = {1 / 1260: "$1/1260$ (five steps per day)", 1 / 252: "$1/252$ (daily) ", 1 / 52: "$1/52$ (weekly) ",
          1 / 12: "$1/12$ (monthly)", 1 / 4: "$1/4$ (quarterly)"}
lines = [r"\begin{tabular}{lccc}", r"\toprule",
         r"$\Delta t$ & growth-rate gap & gap$/\Delta t$ & $|\pi_{\mathrm{disc}} - \pi^{*}|$ \\", r"\midrule"]
for r in rows:
    lab = next(v for k, v in labels.items() if abs(k - r["dt"]) < 1e-12)
    lines.append(f"{lab} & {tex_sci(r['growth_rate_gap'])} & {tex_sci(r['growth_rate_gap_over_dt'])} & "
                 f"{tex_sci(r['pi_fraction_gap'])} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "tables").mkdir(exist_ok=True)
(ROOT / "tables" / "merton_finite_step_correction.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# %% [markdown]
# ## 5. The coupled log-wealth difference and the cross-check
#
# The first-order law predicts a mean of about $-cT\Delta t$ for the coupled discrete-versus-continuous log-wealth
# difference at $\pi^\star$. The antithetic estimate of $\mathbb E[\log X^\star]$ is cross-checked against an
# independent draw; the independent estimator's standard error is $\sqrt{n\,\mathrm{Var}/N}$ with $n$ steps, the
# one-step variance of $\log(1+\hat\pi(G-1))$ from the quadrature, and $N$ independent paths.

# %%
coupled = gbm["verdicts"]["merton_correction"]["coupled_logwealth_gap"]["max_abs_gap"]
pred = [abs(c_const * c["measurements"]["T"] * c["measurements"]["dt"]) for c in cells]
pred_z = [p / c["measurements"]["merton_gap_se"] for p, c in zip(pred, cells)]
print(f"coupled max {coupled:.3e}; |c T dt| max {max(pred):.3e}; in standard errors {max(pred_z):.3f}")
N.put(GBM, "coupled_gap_bound", ceil_to(coupled * 1e5, 0) / 1e5, at="Brownian path) sits below $")
N.put(GBM, "first_order_mean_bound", max(pred), at="$-cT\\Delta t$, below $")
N.put(GBM, "first_order_mean_in_se", ceil_to(max(pred_z), 1), at="in magnitude and below $")
excl = gbm["verdicts"]["interval_summary"]["coupled_gap"]
N.put(GBM, "chance_count_coupled", excl["n_cells_with_exact_mean"] * 0.05, at="sizes exclude it, against $")

zs, diffs = [], []
for c in cells:
    m = c["measurements"]
    g = step_returns(m["dt"])
    lv = np.log(np.clip(1 + m["pi_hat_disc"] * (g - 1), 1e-300, None))
    var = float(np.sum(weights * (lv - np.sum(weights * lv)) ** 2))
    se = math.sqrt(m["n_steps"] * var / min(m["n_paths_effective"], 50_000))
    d = m["mean_logwealth_antithetic"] - m["mean_logwealth_independent"]
    zs.append(d / se)
    diffs.append(abs(d))
z2 = float(np.sum(np.square(zs)))
p_z2 = float(stats.chi2.sf(z2, len(zs)))
rel = [c["measurements"]["antithetic_rel_bias"] for c in cells]
worst = max(cells, key=lambda c: c["measurements"]["antithetic_rel_bias"])["measurements"]
assert sum(r > 0.02 for r in rel) == 7 and worst["T"] == 0.5 and worst["dt"] == min(dts)
print(f"cross-check: max |difference| {max(diffs):.2e}; squared z-scores {z2:.2f} on {len(zs)} (P = {p_z2:.3f})")
N.put(GBM, "cross_check_max_difference", max(diffs), at="the two differ by at most $")
N.put(GBM, "cross_check_z2", z2, at="squared $z$-scores sum to $")
N.put(GBM, "cross_check_p", p_z2, at="$20$ configurations ($P=")
N.put(GBM, "cross_check_max_relative", max(rel), at="configurations and reaches $")
N.put(GBM, "reference_magnitude", worst["mean_logwealth_antithetic"], at="magnitude $\\mathbb{E}[\\log X^{*}] \\approx")

# %% [markdown]
# ## 6. The growth-rate cost of a CRRA investor
#
# At the finest step, the measured cost $\mathbb E[\log X^\star_T]-\mathbb E[\log X^{(\rho)}_T]$ against the
# second-order expression $\tfrac12\sigma^2(\pi_\rho-\pi^\star)^2T$.

# %%
finest = [c for c in cells if c["measurements"]["dt"] == min(dts)]
worst_dev, xs, ys = 0.0, [], []
for c in finest:
    ps = c["measurements"]["per_strategy"]
    t_h = c["measurements"]["T"]
    base = ps["logopt_disc"]["mean_log_wealth_disc"]
    for k, v in ps.items():
        if k.startswith("crra_"):
            cost = base - v["mean_log_wealth_disc"]
            second_order = 0.5 * sigma ** 2 * (v["pi"] - pi_star) ** 2 * t_h
            worst_dev = max(worst_dev, abs(cost - second_order) / second_order)
            xs.append(abs(v["pi"] - pi_star))
            ys.append(cost / t_h)
slope2 = float(np.polyfit(np.log(xs), np.log(ys), 1)[0])
print(f"largest relative distance from the second-order cost {worst_dev:.5f}; log-log slope {slope2:.4f}")
N.put(GBM, "cost_within", ceil_to(worst_dev, 4), at="this expression to within $")
N.put(GBM, "cost_slope", slope2, at="a log--log slope of $")

# %% [markdown]
# ## 7. One-minute FX bars (figure)

# %%
npl.draw_fx_dominance(fx, FIG / "numeraire_dominance_fx_bars.pdf")
oos = fx["numeraire_dominance_outofsample"]
in_gammas = fx["config"]["gammas"]
oos_rhos = [float(k.split("_")[1]) for k in oos if k.startswith("crra_")]
assert fx["insample_dominance"]["max_realized_ratio"] == 1.0
N.put(FX, "ci_level", 0.95, at="per comparator, with $")
N.put(FX, "insample_gammas", in_gammas, at=["segment, for $\\gamma\\in\\{", "\\gamma\\in\\{0.25,\\allowbreak",
                                           "0.5,\\allowbreak"])
N.put(FX, "outofsample_rhos", oos_rhos, at=["for $\\rho\\in\\{", "for $\\rho\\in\\{0.25,", "for $\\rho\\in\\{0.25,0.5,",
                                           "the cap binds for $\\rho=", "configurations and for $\\rho=",
                                           "comparators at $\\rho\\in\\{", "at $\\rho\\in\\{0.25,", "at $\\rho="])
N.put(FX, "outofsample_gammas", [1 - r for r in oos_rhos],
      at=["with $\\gamma=1-\\rho\\in\\{", "$\\gamma=1-\\rho\\in\\{0.75,", "\\gamma=1-\\rho\\in\\{0.75,0.5,-",
          "ones except at $\\gamma="])
N.put(FX, "cap_share", 0.95, at=",0.5,-0.5,-1\\}$, capped at $")
N.put(FX, "realized_rho_1_5", oos["crra_1.5"]["mean_rel_return_pooled"], at="\\widehat{X}]$ is $")
N.put(FX, "realized_rho_2", oos["crra_2"]["mean_rel_return_pooled"], at="is $1.03$ at $\\rho=1.5$, $")
N.put(FX, "realized_adaptive", oos["adaptive_numeraire"]["mean_rel_return_pooled"], at="$1.04$ at $\\rho=2$, $")
N.put(FX, "realized_buy_and_hold", oos["buy_and_hold"]["mean_rel_return_pooled"], at="adaptive num\\'eraire, and $")
assert oos["crra_0.25"]["mean_rel_return_pooled"] < 1 and oos["crra_0.5"]["mean_rel_return_pooled"] < 1
bh = [c["measurements"]["insample_dominance"]["buy_and_hold_raw_ratio"] for c in fx_cells]
assert sum(b > 1 for b in bh) == 1
N.put(FX, "buy_and_hold_insample_max", max(bh), at="$16$ configurations, at $")

# The stored counts are of one-step bets. A pair's first bar has no return, and a block's first return has no earlier
# return to bet against, so the minute bars are the bets plus one per pair and one per block.
bets = sum(c["measurements"]["n_one_step_bets"] for c in fx_cells)
assert bets == fx["provenance"]["n_one_step_bets_total"]
minute_bars = bets + len({c["measurements"]["pair"] for c in fx_cells}) + len(fx_cells)
print(f"one-step bets {bets}; minute bars {minute_bars}")
N.put(FX, "minute_bars", minute_bars, at="at a tractable scale: $")
N.put(MAIN, "minute_bars_main", minute_bars, at="the high-frequency study $")

# %% [markdown]
# ## 8. Betting baselines from the literature (figure)

# %%
npl.draw_bakeoff(bake, FIG / "numeraire_bakeoff.pdf")
streams = bake["provenance"]["streams"]
bcfg = bake["config"]
power = bake["anytime_power_at_T"]
traj = bake["trajectory"]
treat = {"colon": "Lev+5FU", "criteo_visit": "treated", "criteo_conversion": "treated", "diabetic": "treated_eye"}
control = {"colon": "Obs", "criteo_visit": "control", "criteo_conversion": "control", "diabetic": "untreated_eye"}
rates = {s: {a: v["rate"] for a, v in d["arms"].items()} for s, d in streams.items()}
all_rates = [r for d in rates.values() for r in d.values()]
N.put(BO, "base_rate_range", [min(all_rates), max(all_rates)],
      at=["the real base rates span $", "rates span $0.002$ to $"])
N.put(BO, "misspecified_alternative", bcfg["wald_misspec_odds"], at="\\mid d \\neq 0) =")


def discordant_odds(pa: float, pb: float) -> float:
    return pa * (1 - pb) / (pa * (1 - pb) + pb * (1 - pa))


N.put(BO, "realized_odds_colon", discordant_odds(rates["colon"][treat["colon"]], rates["colon"][control["colon"]]),
      at="the realized values are $")
N.put(BO, "realized_odds_diabetic",
      discordant_odds(rates["diabetic"][treat["diabetic"]], rates["diabetic"][control["diabetic"]]),
      at="values are $0.33$ and $")

# The validation of the implementations on cases with known answers.
errs = [valid["agrapa_err"], valid["ons_err"], valid["grapa_err"]]
nulls = [valid[f"null_rejrate_{k}"] for k in ("agrapa", "ons", "up", "laplace")]
assert valid["signs_agree"] and valid["type_I_all_within_alpha_plus_0.02"]
N.put(BO, "validation_terminal_errors", [min(errs), max(errs)],
      at=["bet, with terminal errors $", "terminal errors $0.010$--$"])
N.put(BO, "validation_crra_limit", valid["crra_limit_err"], at="bet at $\\gamma \\to 0$ to $")
N.put(BO, "validation_null_rates", [min(nulls), max(nulls)], at=["null rejection rate at $", "rate at $0.045$--$"])
N.put(BO, "alpha", bcfg["alpha"], at=["against a nominal $", "the nominal $\\alpha =", "two-sided test at level $"])

# %% [markdown]
# ## 9. Power at 600 pairs and along the path

# %%
literature = ["grapa", "agrapa", "ons", "univ_portfolio", "mixture_laplace"]
assert bake["headline"]["wald_correct_vs_kelly_max_abs_power_diff"] == 0.0
N.put(BO, "wald_kelly_difference", bake["headline"]["wald_correct_vs_kelly_max_abs_power_diff"],
      at="power between the two is $")
col = power["colon"]
N.put(BO, "colon_log_power", col["kelly_oracle"], at=["bet attains anytime power $", ".975$ against its $"])
assert col["agrapa"] == col["univ_portfolio"] == col["mixture_laplace"]
N.put(BO, "colon_agrapa_up_mixture", col["agrapa"], at="the uniform mixture reach $")
assert col["ons"] == col["grapa"]
N.put(BO, "colon_ons_grapa", col["ons"], at="and ONS and GRAPA reach $")
lam = bake["headline"]["adaptive_lambda_convergence"]["colon"]
N.put(BO, "colon_terminal_bets", [lam["terminal_lambda_mean"][k] for k in ("agrapa", "ons", "grapa")],
      at=["to the oracle log bet ($-", "log bet ($-0.653$, $-", "bet ($-0.653$, $-0.654$, $-"])
N.put(BO, "colon_oracle_bet", lam["oracle_kelly_lambda"], at="$-0.682$ against $-")


def lead(stream: str, a: str, b: str) -> np.ndarray:
    t = traj[f"{stream}|effect"]["tests"]
    return np.asarray(t[a]) - np.asarray(t[b])


lead_colon = {k: float(lead("colon", "kelly_oracle", k).max()) for k in literature}
lead_diab = {k: float(lead("diabetic", "kelly_oracle", k).max()) for k in literature}
print("largest lead of the oracle along the path: colon", lead_colon, "| diabetic", lead_diab)
N.put(BO, "lead_at_least", floor_to(min(lead_colon.values()), 1), at="baseline's by at least $")
N.put(BO, "lead_colon", max(lead_colon.values()), at=["baselines by up to $", "at least $0.2$, by up to $"])
N.put(BO, "lead_diabetic", max(lead_diab.values()), at=["on the colon stream and $", "$140$ pairs, and by up to $"])
visit = power["criteo_visit"]
adaptive = [visit[k] for k in literature]
N.put(BO, "visit_adaptive_rates", [min(adaptive), max(adaptive)],
      at=["and the adaptive rules in $", "rules in $4\\%$ to $", "adaptive rules reject in $", "reject in $3.8\\%$ to $"])
assert visit["kelly_oracle"] == 0.0

crra_g = bcfg["crra_gammas"]
over = [g for g in crra_g if g > 0]
N.put(BO, "overbet_gammas", over, at=["bets at $\\gamma\\in\\{", "bets at $\\gamma\\in\\{0.25,",
                                     "at $\\gamma\\in\\{0.25,0.5,", "log bet, at $\\gamma\\in\\{",
                                     "bet, at $\\gamma\\in\\{0.25,", "the CRRA bets at $\\gamma=",
                                     "$\\gamma=0.5$ and $\\gamma=", "from $0.7\\%$ at $\\gamma=", "to $11.5\\%$ at $\\gamma="])
over_power = [col[f"crra_{g:g}"] for g in over]
N.put(BO, "colon_overbet_power", [min(over_power), max(over_power)],
      at=["than the log bet, reach $", "log bet, reach $0.935$--$"])
assert col["crra_0.5"] == col["crra_0.75"]
N.put(BO, "colon_capped_overbets", col["crra_0.5"], at="that bound, so both read $")

# The betting-fraction arm of the CRRA sweep, at the leverage cap 1.8.
arm_b = sweep["armB_fraction"]
cap = max(abs(v["lambda"]) for v in arm_b.values() if not v["lambda_interior"])
N.put(BO, "sweep_cap", cap, at="the bound at $|\\lambda|\\le")
N.put(BO, "sweep_gamma", arm_b["0.5"]["gamma"], at="places the bet at $\\gamma=")
N.put(BO, "sweep_lambda", arm_b["0.5"]["lambda"], at="at its optimum $\\lambda=-")
N.put(BO, "sweep_power", arm_b["0.5"]["power"], at="horizon, where it reaches $")
N.put(BO, "colon_underbet_power", col["crra_-1"], at="stakes less, reaches $")
# "Ties" within the study's tie threshold on every stream.
assert all(abs(power[s]["crra_-1"] - power[s]["kelly_oracle"]) <= bcfg["tie_threshold"] for s in power)
assert bake["headline"]["ties_with_kelly"]["crra_-1"] == bake["headline"]["n_effect_streams"] == 4

over_lead = max(float(lead("colon", f"crra_{g:g}", "kelly_oracle").max()) for g in over)
over_trail = max(float(lead("colon", "kelly_oracle", f"crra_{g:g}").max()) for g in over)
under_trail_colon = float(lead("colon", "kelly_oracle", "crra_-1").max())
under_trail_diab = float(lead("diabetic", "kelly_oracle", "crra_-1").max())
N.put(BO, "overbet_lead", over_lead, at="lead the log bet by up to $")
N.put(BO, "overbet_trail", over_trail, at="and trail it by up to $")
N.put(BO, "underbet_trail_colon", under_trail_colon, at="trails it by up to $")
N.put(BO, "underbet_trail_diabetic", under_trail_diab, at="pairs there, and by up to $")

# %% [markdown]
# ## 10. Level, and the two streams with small effects
#
# The Monte-Carlo standard error of a rejection rate near the nominal level over 600 replays is
# $\sqrt{\alpha(1-\alpha)/600}$. The fixed-sample comparison uses a two-sided test of the mean paired difference at
# level 0.05 and power 0.8, whose minimal detectable difference at $n$ pairs is
# $(z_{0.975}+z_{0.8})\sqrt{\mathrm{Var}(d)/n}$ with $\mathrm{Var}(d)=p_A(1-p_A)+p_B(1-p_B)$.

# %%
t1 = bake["type_I_error"]["per_test_per_null_cell"]
wm = sorted(t1["wald_misspec"].values(), reverse=True)
assert max(t1["wald_misspec"], key=t1["wald_misspec"].get).startswith("colon")
N.put(BO, "misspecified_type_i", wm[:2], at=["anytime type-I errors are $", "errors are $0.060$ and $"])
mc_se = math.sqrt(bcfg["alpha"] * (1 - bcfg["alpha"]) / bcfg["n_seeds"])
N.put(BO, "monte_carlo_se", mc_se, at="Monte-Carlo standard error ($")
others = max(v for k, d in t1.items() if k != "wald_misspec" for v in d.values())
N.put(BO, "other_type_i_max", others, at="test stays at or below $")

pv_t, pv_c = rates["criteo_visit"][treat["criteo_visit"]], rates["criteo_visit"][control["criteo_visit"]]
pc_t, pc_c = rates["criteo_conversion"][treat["criteo_conversion"]], rates["criteo_conversion"][control["criteo_conversion"]]
N.put(BO, "visit_difference", pv_t - pv_c, at="the arm difference is $")
law = np.array([pv_c * (1 - pv_t), pv_t * pv_c + (1 - pv_t) * (1 - pv_c), pv_t * (1 - pv_c)])  # u = 0, 1/2, 1
lam_v = bake["headline"]["adaptive_lambda_convergence"]["criteo_visit"]["oracle_kelly_lambda"]
log_capital = bcfg["horizon"] * float(np.sum(law * np.log(1 + lam_v * (np.array([0.0, 0.5, 1.0]) - bcfg["m"]))))
N.put(BO, "visit_expected_log_capital", log_capital, at="after $600$ pairs is $")
N.put(BO, "log_threshold", math.log(1 / bcfg["alpha"]), at="threshold $\\log 20\\approx")
null_visit = [t1[k][c] for k in literature for c in t1[k] if c.startswith("criteo_visit")]
N.put(BO, "visit_null_rates", [min(null_visit), max(null_visit)], at=["above their rates of $", "their rates of $0.8\\%$ to $"])
N.put(BO, "visit_overbet_rates", [visit["crra_0.25"], visit["crra_0.75"]],
      at=["as the stake grows, from $", "at $\\gamma=0.25$ to $"])
assert max(power["criteo_conversion"].values()) == 0.0
N.put(BO, "conversion_power", max(power["criteo_conversion"].values()), at="endpoint every test reads $")

z_sum = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)


def detectable(pa: float, pb: float, n: int) -> float:
    return z_sum * math.sqrt((pa * (1 - pa) + pb * (1 - pb)) / n)


ratio_visit = detectable(pv_t, pv_c, bcfg["horizon"]) / (pv_t - pv_c)
ratio_conv = detectable(pc_t, pc_c, bcfg["horizon"]) / (pc_t - pc_c)
pairs_visit = (z_sum / (pv_t - pv_c)) ** 2 * (pv_t * (1 - pv_t) + pv_c * (1 - pv_c))
pairs_conv = (z_sum / (pc_t - pc_c)) ** 2 * (pc_t * (1 - pc_t) + pc_c * (1 - pc_c))
print(f"detectable / observed: visit {ratio_visit:.2f}, conversion {ratio_conv:.2f}; "
      f"pairs needed {pairs_visit:.0f} and {pairs_conv:.0f}")
N.put(BO, "power_level", 0.8, at="level $0.05$ with $")
N.put(BO, "detectable_ratio_visit", ratio_visit, at="resolves differences about $")
N.put(BO, "detectable_ratio_conversion", ratio_conv, at="visit difference and $")
N.put(BO, "conversion_difference", pc_t - pc_c, at="conversion difference of $")

# %% [markdown]
# ## 11. The summaries against the per-cell rows
#
# The FX summary and the comparison of betting baselines each pool rows that the study also stored one per cell.
# Copied values must agree exactly; a pooled mean is recomputed to within 1e-12.

# %%
def same(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


# One-minute FX bars.
assert len(fx_cells) == fx["provenance"]["n_cells"] == fx["insample_dominance"]["n_cells"]
for row, c in zip(fx["per_cell_summary"], fx_cells):
    m = c["measurements"]
    assert row["cell_id"] == c["cell_id"] and row["n_one_step_bets"] == m["n_one_step_bets"]
    assert row["pi_star"] == m["pi_star"] and row["all_dominated"] == m["all_competitors_dominated"]
for k, v in oos.items():
    vals = [c["measurements"]["comparators"][k]["mean_rel_return"] for c in fx_cells]
    assert same(v["per_cell"], vals) and abs(v["mean_rel_return_pooled"] - float(np.mean(vals))) <= 1e-12
    assert v["frac_cells_dominated"] == float(np.mean(np.array(vals) <= 1.0 + 1e-9))
ins = [c["measurements"]["insample_dominance"] for c in fx_cells]
assert fx["insample_dominance"]["max_realized_ratio"] == max(max(d["ratios"].values()) for d in ins)
assert fx["insample_dominance"]["n_cells_holding"] == sum(d["holds"] for d in ins)

# Betting baselines: every effect cell and every null cell.
t1 = bake["type_I_error"]["per_test_per_null_cell"]
for cid, c in bake_cells.items():
    m, cfg_c = c["measurements"], c["config"]
    s_name, regime = m["stream"], m["regime"]
    assert cid == f"{s_name}_{regime}" and c["exit_status"] == "ok" and cfg_c["horizon"] == bcfg["horizon"]
    assert same(traj[f"{s_name}|{regime}"]["tests"], {k: t["power_path"] for k, t in m["tests"].items()})
    if regime == "effect":
        assert same(power[s_name], {k: t["power_at_T"] for k, t in m["tests"].items()})
        conv = bake["headline"]["adaptive_lambda_convergence"][s_name]
        assert same(conv, {"oracle_kelly_lambda": m["oracle_kelly_lambda"],
                           "terminal_lambda_mean": m["terminal_lambda_mean"]})
        arm_rates = rates[s_name]
        assert (m["rate_A"], m["rate_B"]) == (arm_rates[treat[s_name]], arm_rates[control[s_name]])
    else:
        assert all(t1[k][s_name] == t["rej_rate"] for k, t in m["tests"].items())
null_ids = [c for c in bake_cells.values() if c["measurements"]["regime"] == "null"]
assert all(bake["type_I_error"]["max_over_null_cells"][k] == max(t1[k].values()) for k in t1)
assert len(power) == sum(c["measurements"]["regime"] == "effect" for c in bake_cells.values())
assert sum(len(v) for v in t1.values()) == len(t1) * len(null_ids)
print(f"FX: {len(fx_cells)} rows; baselines: {len(bake_cells)} rows agree with their summaries")

# %% [markdown]
# ## 12. Counts and settings the text prints as whole numbers
#
# The step sizes, sample sizes and counts of the three studies, read from the stored results. Where the text bounds
# a number ("within"), the bound is the smallest power of ten above the stored value. Some counts are spelled out in
# words; they are recorded with the words printed before them.

# %%
gcfg, gm = gbm["config"], [c["measurements"] for c in gbm["results"]]
assert all(abs(1 / dt - round(1 / dt)) < 1e-9 for dt in gcfg["dts"])  # each step size is 1/k
N.put(GBM, "step_sizes", gcfg["dts"], at="step sizes $\\delta t \\in \\{")
N.put(GBM, "paths", gcfg["n_paths"], at="ratios use $B = ")
N.put(GBM, "configurations", len(gm), at=["except at six of the ", "configuration. Of the $", "sum to $15.0$ over the $",
                                          "exceeds two percent at seven of the "])
capped_paths = [m["n_paths_effective"] for m in gm if m["paths_capped_for_memory"]]
N.put(GBM, "configurations_capped", len(capped_paths), at="per configuration, except at ")
N.put(GBM, "capped_paths_range", [min(capped_paths), max(capped_paths)], at="memory caps the count at $")
N.put(GBM, "bootstrap_resamples", gcfg["n_boot"], at="bootstrap interval from $")
N.put(GBM, "quadrature_nodes", len(nodes), at="four smallest of the $")
N.put(GBM, "nodes_outside_ruin", int(keep.sum()), at=["first-order condition over the $", "at the root over the $"])
N.put(GBM, "competitor_intervals", len(comp), at="monthly), one of the $")
N.put(GBM, "competitor_intervals_above_below", [len(above), len(below)], at=["monthly), ", "lies above $1$ and "])
off_iv = gbm["verdicts"]["interval_summary"]["resolved_steps"]["off_optimal_competitors"]
assert off_iv["n_checks"] == len(off)
N.put(GBM, "off_optimal_estimates", len(off), at="resolved steps, $40$ of the $")
N.put(GBM, "off_optimal_above_one", sum(v["mean_ratio"] > 1 for v in off), at="On the resolved steps, $")
N.put(GBM, "off_optimal_intervals_above_below", [off_iv["n_ci_above_one"], off_iv["n_ci_below_one"]],
      at=["by at most $0.024$. ", "lies above $1$ and "])
# The first-order law predicts a negative coupled mean at every configuration; these estimates are positive.
N.put(GBM, "coupled_means_positive", sum(m["merton_gap_mean"] > 0 for m in gm), at="estimated means, $")
N.put(GBM, "coupled_intervals_with_exact_mean", excl["n_cells_with_exact_mean"], at="Two of the $")
N.put(GBM, "coupled_intervals_excluding", excl["n_ci_excluding_exact_mean"], at="mean of this difference. ")
N.put(GBM, "cross_check_relative_threshold", 0.02, at="The relative difference exceeds ")
N.put(GBM, "cross_check_above_threshold", sum(r > 0.02 for r in rel), at="exceeds two percent at ")
lowest_rho = min(gcfg["gammas"])
N.put(GBM, "lowest_rho_fraction", gbm["kelly_fraction"] / lowest_rho, at="with fraction $")
for label, dt, anchor in [("monthly", 1 / 12, "gross return at $"), ("quarterly", quarterly, "monthly step and at $")]:
    ruined = [m["per_strategy"][f"crra_{lowest_rho:g}"]["n_bankrupt_steps"] for m in gm if abs(m["dt"] - dt) < 1e-12]
    N.put(GBM, f"nonpositive_returns_{label}", [min(ruined), max(ruined)], at=anchor)

# The quarterly root over all 96 nodes: with a = 1 - G_min and S the condition summed over the other nodes, the root
# sits at 1/a - w_min/S, to first order in the weight w_min of the smallest node.
i_min = int(np.argmin(gq))
others = np.arange(gq.size) != i_min
s_bound = float(np.sum(weights[others] * (gq[others] - 1) / (1 + (gq[others] - 1) / (1 - gq[i_min]))))
root_distance = float(weights[i_min]) / s_bound
assert s_bound > 0 and 0 < root_distance < 1e-60
print(f"distance of the quarterly root from the positivity bound: {root_distance:.3e}")
N.put(GBM, "root_distance_bound", 10.0 ** math.ceil(math.log10(root_distance)), at="condition lies within $")
N.put(MAIN, "root_distance_bound_main", 10.0 ** math.ceil(math.log10(root_distance)), at="condition lies within $")

ms_fx = [c["measurements"] for c in fx_cells]
N.put(FX, "configurations", len(ms_fx), at=["The experiment has $", "$12$ of the $", "intervals over the $",
                                            "comparators across all $", "$9$ of the $", "one of the $"])
N.put(FX, "bars_per_configuration", minute_bars / len(ms_fx), at="of the year, about $")
assert len({m["n_paths"] for m in ms_fx}) == 1
N.put(FX, "sub_paths", ms_fx[0]["n_paths"], at="split into $")
N.put(FX, "sub_path_bars", float(np.mean([m["path_len"] for m in ms_fx])), at="sub-paths of about $")
negative = [m["pair"] for m in ms_fx if m["pi_star"] < 0]
N.put(FX, "warmup_fraction_positive", sum(m["pi_star"] > 0 for m in ms_fx), at="fraction is positive on $")
N.put(FX, "warmup_fraction_negative", [negative.count("USDJPY"), negative.count("EURUSD")], at=["and negative on ",
                                                                                                "USD/JPY blocks and "])
assert len(negative) == 4
for rho in (0.25, 0.5):
    binds = sum(abs(m["comparators"][f"crra_{rho:g}"]["pi"]) < abs(m["pi_star"] / rho) * (1 - 1e-12) for m in ms_fx)
    N.put(FX, f"cap_binds_rho_{rho:g}", binds, at=f"for $\\rho={rho:g}$ in $")
N.put(FX, "buy_and_hold_insample_above_one", sum(b > 1 for b in bh), at="in sample it exceeds $1$ in ")

N.put(BO, "replays", bcfg["n_seeds"], at=["advertising tests, over $", "$120$ of the $", "none of the $",
                                          "0.009$ at $"])
N.put(BO, "pairs", bcfg["horizon"], at=["$600$ replays of $", "\\textbf{By $", "residual gaps at $",
                                        "no such margin is found at $", "\\textbf{At $", "can match it at $",
                                        "capital after $", "conversion endpoint every test reads $0.000$. At $"])
N.put(BO, "grapa_replays", bcfg["n_seeds_grapa"], at="runs on $")


def peak_pair(stream: str, a: str, b: str) -> tuple[float, int]:
    d = lead(stream, a, b)
    return float(d.max()), int(np.argmax(d)) + 1  # pairs are counted from 1


for stream, anchors in [("colon", ["on the colon stream, near $", "near $100$ to $"]),
                        ("diabetic", ["retinopathy stream, near $", "near $40$ to $"])]:
    at_pair = [peak_pair(stream, "kelly_oracle", k)[1] for k in literature]
    N.put(BO, f"lead_pairs_{stream}", [min(at_pair), max(at_pair)], at=anchors)
N.put(BO, "overbet_lead_pair", max(peak_pair("colon", f"crra_{g:g}", "kelly_oracle") for g in over)[1],
      at="by up to $0.12$ near $")
N.put(BO, "overbet_trail_pair", max(peak_pair("colon", "kelly_oracle", f"crra_{g:g}") for g in over)[1],
      at="by up to $0.13$ near $")
N.put(BO, "underbet_trail_pair_colon", peak_pair("colon", "kelly_oracle", "crra_-1")[1], at="by up to $0.32$ near $")
N.put(BO, "underbet_trail_pair_diabetic", peak_pair("diabetic", "kelly_oracle", "crra_-1")[1],
      at="by up to $0.33$ near $")
N.put(BO, "threshold_e_value", 1 / bcfg["alpha"], at="the threshold $\\log ")
N.put(BO, "visit_oracle_rejections", visit["kelly_oracle"] * bcfg["n_seeds"], at="reaches the threshold in ")
N.put(BO, "pairs_needed", [pairs_visit, pairs_conv], at="would need about $")

# %%
N.write(RES / "numbers_numeraire.json")
print(json.dumps(N.groups, indent=1)[:1000])
