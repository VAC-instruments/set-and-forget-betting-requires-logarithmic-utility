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
# # When the value of side information depends on wealth
#
# The paper's converse theorem takes a signal $G$ with finitely many values that is informative about the market:
# the mutual information $I(\mathcal F_T;G)$ is positive. If the value of side information $V_T(x)$ then does not
# depend on the initial wealth $x$, the utility is the logarithm, among utilities whose $\psi(r)=rI(r)$ has
# one-signed curvature. This notebook reads the study that checks this on markets whose laws are known in closed
# form. On the discrete markets every value function is a finite sum or a one-dimensional root-find. On the
# Gaussian market adaptive quadrature gives the values. Nothing is sampled. The notebook draws the study's figure
# and records the numbers the paper prints about it.
#
# The input is `../results/side_information_exact_markets.json`: one record per market and utility (`cells`), the
# markets themselves (`markets`), the wealth grid (`x_grid`) and the Gaussian market built so that a utility
# outside the curvature hypothesis has wealth-independent value (`gaussian_market`). The study also wrote one row
# per market, utility and formulation, `../results/side_information_exact_markets_cells.json`; section 5 checks
# the summary against those rows. The figure goes to `../figures/wealth_independence_converse.pdf` and the numbers
# to `../results/numbers_side_information.json`.
#
# Market names: `F_T<T>_MI<I>` is the two-component Bernoulli market at depth $T$ and mutual information $I$;
# `M_b<b>_T<T>_MI<I>` is an i.i.d. market whose one-step density ratio takes $b$ values; `rootD_*` are eight-point
# markets whose side information has $D(\nu)=0$ at the frequency $\nu$ in the name; `trivial_*` carry side
# information independent of the market.
#
# Run it from this directory.

# %% [markdown]
# Before the first run, install the pinned packages from this folder: `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import json
import math
from pathlib import Path

import side_information_plots as sp
from reported import Reported, floor_to

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"

res = json.loads((RES / "side_information_exact_markets.json").read_text())
cells, markets = res["cells"], res["markets"]
gauss = res["gaussian_market"]
N = Reported()
# Named after the paper's source file that prints these numbers, which is not in this repository.
G = "wealth-independence-converse"

# %% [markdown]
# ## 1. The figure
#
# Panel (a) follows one eight-point market whose side information has $D(2)=0$. Panel (b) plots the relative spread
# $r_V=\mathrm{rms}_x(V_T-\overline{V_T})/|\overline{V_T}|$ of every cell on the discrete markets whose side
# information is informative, and of the single-log-frequency profiles on the Gaussian market. On the `trivial_*`
# markets $V_T=0$ and $r_V$ is undefined, so the last column plots each cell's `abs_V_max / abs_uF_max` instead. A
# value below the dashed line is drawn in the shaded band, not at its size.

# %%
sp.draw_wealth_independence({"cells": cells, "markets": markets, "x_grid": res["x_grid"], "p4c": gauss},
                            FIG / "wealth_independence_converse.pdf")

# %% [markdown]
# ## 2. The markets and utilities

# %%
f_markets = [m for m in markets if m["kind"] == "F"]
m_markets = [m for m in markets if m["kind"] == "M"]
f_levels = sorted({float(m["market"].split("_MI")[1]) for m in f_markets})
m_levels = sorted({m["target_mi"] for m in m_markets})
assert sorted({m["T"] for m in f_markets}) == [4, 8, 16, 32] and sorted({m["T"] for m in m_markets}) == [4, 8, 16]
assert sorted({m["b"] for m in m_markets}) == [2, 4, 8]
N.put(G, "value_of_information_market_levels", f_levels, at="16,32\\}$ and $I(\\F_T;G)\\in\\{")
N.put(G, "b_point_market_levels", m_levels, at="8,16\\}$ and $I(\\F_T;G)\\in\\{")

# The logarithms of the b step values are evenly spaced over one span.
spans = {round(math.log(m["xi_max"]) - math.log(m["xi_min"]), 12) for m in m_markets if m["b"] > 2}
assert len(spans) == 1
N.put(G, "log_step_span", spans.pop(), at="evenly spaced over a span of $")

crra_gammas = sorted({float(c["utility"].split("_", 1)[1]) for c in cells if c["family"] == "crra"})
mix_pairs = sorted({tuple(float(a) for a in c["utility"].split("_")[1:]) for c in cells if c["family"] == "mix"},
                   reverse=True)
assert crra_gammas == [-1.0, 0.25, 0.5, 0.75], crra_gammas
N.put(G, "crra_exponents", [g for g in crra_gammas if g > 0], at="CRRA at $\\gamma\\in\\{-1,")
N.put(G, "sum_of_powers_first", mix_pairs[0], at="with $(a_1,a_2)=(")
N.put(G, "sum_of_powers_second", mix_pairs[1], at="$(a_1,a_2)=(1.5,3)$ and $(")

# %% [markdown]
# ## 3. Wealth-dependence inside the class
#
# Every tested utility with one-signed curvature of $\psi$ other than the logarithm (CRRA at
# $\gamma\in\{-1,0.25,0.5,0.75\}$ and the two sums of powers) on every discrete market whose side information is
# informative. The Gaussian market is left out: of these utilities only one CRRA member was computed there, and
# section 4 reads it. The smallest spread is printed as a bound ("at least"), so it is recorded rounded down.

# %%
nontrivial = [c for c in cells if not c["market"].startswith("trivial")]
in_class = [c for c in nontrivial if c["family"] in ("crra", "mix")]
logc = [c for c in nontrivial if c["family"] == "log"]
min_all = min(c["rV_decoupled"] for c in in_class)
binomial = [c for c in in_class if c["market"].startswith("F_T") or "_b2_" in c["market"]]
richer = [c for c in in_class if c not in binomial]
assert all(("_b4_" in c["market"]) or ("_b8_" in c["market"]) or c["market"].startswith("rootD") for c in richer)
min_binomial = min(c["rV_decoupled"] for c in binomial)
min_richer = min(c["rV_decoupled"] for c in richer)
assert min_all == min(min_binomial, min_richer)
# At the logarithm the computed value equals I(F_T;G) at every wealth, to the cancellation error.
assert max(max(c["rV_decoupled"], c["rV_per_g"]) for c in logc) < 1e-10
print(f"smallest r_V: every discrete market with informative side information {min_all:.4f}, "
      f"binomial {min_binomial:.4f}, four- and eight-point {min_richer:.4f}")
N.put(G, "smallest_spread_bound", floor_to(min_all, 2), at="curvature has $r_V\\ge")
N.put(G, "smallest_spread_binomial", min_binomial, at="smallest $r_V$ equal to $")
N.put(G, "smallest_spread_four_eight_point", min_richer, at="the binomial markets and $")

# The second insider, who meets one budget equation for each value of G.
min_per_g = min(c["rV_per_g"] for c in in_class)
N.put(G, "smallest_spread_second_insider_bound", floor_to(min_per_g, 2), at="curvature ($r_V\\ge")

# %% [markdown]
# ## 4. Outside the class: the single-log-frequency profile where $D(\nu)=0$
#
# On the eight-point markets built so that $D(\nu)=0$, the value the converse theorem uses (computed against the
# decoupled extension) is flat for the profile at the market's own frequency, and the profile at the other frequency
# is not. For the second insider, who meets one budget equation for each value of $G$, the profile at the market's
# own frequency is not flat either. On the Gaussian market, adaptive quadrature gives the values.

# %%
root_nu = {m["market"]: m["nu"] for m in markets if m["kind"] == "rootD"}
sine = [c for c in nontrivial if c["family"] == "sine" and c["in_class"] and c["nu"] is not None
        and c["market"] in root_nu]
on_root = [c for c in sine if abs(c["nu"] - root_nu[c["market"]]) < 1e-12]
off_root = [c for c in sine if abs(c["nu"] - root_nu[c["market"]]) >= 1e-12]
assert max(c["rV_decoupled"] for c in on_root) < 1e-10
off = [min(c["rV_decoupled"] for c in off_root), max(c["rV_decoupled"] for c in off_root)]
per_g = [min(c["rV_per_g"] for c in on_root), max(c["rV_per_g"] for c in on_root)]
print("other frequency r_V range:", off, "| second insider, profile at the market's own frequency:", per_g)
N.put(G, "other_frequency_spread_low", off[0], at="with $r_V$ between $")
N.put(G, "other_frequency_spread_high", off[1], at="$6\\times10^{-4}$ and $")
N.put(G, "second_insider_profile_spread_low", per_g[0], at="too, with $r_V$ between $")
N.put(G, "second_insider_profile_spread_high", per_g[1], at="$1.4\\times10^{-7}$ and $")

root = gauss["root"]
by_u = {c["utility"]: c for c in gauss["cells"]}
eps = sorted(float(u.split("_")[1]) for u in by_u if u.startswith("sine"))
assert all(by_u[u]["rV_decoupled"] < 1e-10 for u in by_u if u.startswith("sine") or u == "log")
assert root["D_abs"] < 1e-12
N.put(G, "gaussian_step_variance", gauss["sigma"] ** 2, at="\\sigma^2)$, $\\sigma^2=")
N.put(G, "gaussian_cell_probabilities", root["q"], at=["the lowest cell, equal to $", "equal to $0.255$, $",
                                                       "$0.255$, $0.299$, $", "$0.299$, $0.067$ and $"])
N.put(G, "gaussian_mutual_information", root["mi"], at="$D(1)=0$ at $I(\\F_2;G)=")
N.put(G, "gaussian_profile_amplitudes", eps, at="and $\\varepsilon\\in\\{")
(crra_u,) = [u for u in by_u if u.startswith("crra")]
N.put(G, "gaussian_crra_exponent", float(crra_u.split("_")[1]), at="while CRRA at $\\gamma=")
N.put(G, "gaussian_crra_spread", by_u[crra_u]["rV_decoupled"], at="the same market has $r_V=")

# The market of panel (a): the root market at the larger frequency.
rep = max((m for m in markets if m["kind"] == "rootD"), key=lambda m: m["nu"])
N.put(G, "panel_a_mutual_information", rep["mi"], at="$T=16$, $I(\\F_T;G)=")
assert rep["T"] == 16

# %% [markdown]
# ## 5. The summary against the per-cell rows
#
# Each summary record gives two rows, one per formulation: the decoupled extension and the second insider (`per_g`).
# Each Gaussian-market record gives one row, computed by adaptive quadrature. Every value is copied from the same
# run, so they must agree exactly.

# %%
rows = {r["cell_id"]: r for r in json.loads((RES / "side_information_exact_markets_cells.json").read_text())["cells"]}


def same(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


assert len(rows) == 2 * len(cells) + len(gauss["cells"])
for c in cells:
    for form, suffix in (("decoupled", "decoupled"), ("per_g", "per_g")):
        r = rows[f"{c['market']}|{c['utility']}|{form}"]
        assert r["config"]["x_grid"] == c["x"] == res["x_grid"] and r["exit_status"] == "ok"
        m = r["measurements"]
        assert same(m["V"], c[f"V_{suffix}"]) and same(m["rV"], c[f"rV_{suffix}"])
        assert same(m["slope"], c[f"slope_{suffix}"]) and same(m["mi"], c["mi"])
        assert same(m["max_budget_residual"], c["max_budget_residual"])
        assert same(m["rho"], c["rho"] if form == "decoupled" else None)
for c in gauss["cells"]:
    r = rows[f"{c['market']}|{c['utility']}|decoupled"]
    assert r["config"]["route"] == "adaptive quadrature" and r["config"]["x_grid"] == c["x"]
    m = r["measurements"]
    assert all(same(m[k], c[ck]) for k, ck in (("V", "V_decoupled"), ("rV", "rV_decoupled"), ("mi", "mi"),
                                               ("V_over_MI_max_rel_err", "V_over_MI_max_rel_err")))
print(f"{len(rows)} per-cell rows agree with the summary")

# %% [markdown]
# ## 6. Counts and settings the text prints as whole numbers
#
# The depths, step counts and wealths of the markets, read from the stored results.

# %%
N.put(G, "value_of_information_depths", sorted({m["T"] for m in f_markets}), at="forensic-plan} at $T\\in\\{")
N.put(G, "b_point_values", sorted({m["b"] for m in m_markets}), at="takes $b\\in\\{")
N.put(G, "b_point_depths", sorted({m["T"] for m in m_markets}), at="equally likely values, at $T\\in\\{")
x_grid = res["x_grid"]
N.put(G, "starting_values", len(x_grid), at="information is evaluated at ")
N.put(G, "wealth_range", [min(x_grid), max(x_grid)], at=["starting values from $x=", "$x=1$ to $x="])
p0_rows = res["p0"]["rows"]
N.put(G, "direct_check_markets", len({r["instance"] for r in p0_rows}), at="checked on ")
N.put(G, "direct_check_wealths", sorted({r["x"] for r in p0_rows}), at=["small markets, at $x=", "at $x=1$ and $x="])
N.put(G, "panel_a_depth", rep["T"], at="eight-point market ($T=")
N.put(G, "wealth_independence_line", res["thresholds"]["TOL_P1_RV"], at="dashed line at $")

# %%
N.write(RES / "numbers_side_information.json")
print(json.dumps(N.groups, indent=1)[:1500])
