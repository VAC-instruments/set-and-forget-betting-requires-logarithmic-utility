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
# # Real streams: an A/B test, expert advice, a clinical trial, the CRRA family, and the truncation mismatch
#
# Six studies on real data.
#
# 1. **Triple identification on an A/B stream** (Criteo Uplift, treatment arm): the three role gaps of the
#    $U_\gamma$ tilt of the plug-in Kelly $e$-process, and the Ville crossing.
# 2. **Hedge on expert-advice streams** (M4 Hourly): the learning-rate horizon-stability gap, and
# 3. the regret-minimizing learning rate by horizon, with a well-specified control.
# 4. **A clinical-trial replay** (the colon adjuvant-chemotherapy trial): anytime power of the Kelly $e$-process
#    against a mis-specified Wald test, the uniform mixture and CRRA scores.
# 5. **Anytime power across the CRRA family**, in a tilt formulation and a betting-fraction formulation.
# 6. **The truncation mismatch on real streams** against each stream's own time-shuffle null.
#
# Inputs, all in `../results/`: `triple_identification_ab_stream.json`, `criteo_stream_facts.json`,
# `hedge_horizon_stability.json`, `hedge_horizon_optimality.json`, `clinical_replay_power.json`,
# `crra_gamma_sweep.json` and `real_truncation_mismatch.json`, each of the last three with its per-cell rows
# (`*_cells.json`), and `numeraire_bakeoff.json` for one cross-reference. Section 7 checks each of the three summaries
# against its rows. The figures go to `../figures/` and the numbers to `../results/numbers_real_streams.json`.
#
# Run it from this directory.

# %% [markdown]
# Before the first run, install the pinned packages from this folder: `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import special

import streams_plots as sp
from reported import Reported, floor_to

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def load(name: str):
    return json.loads((RES / name).read_text())


ab = load("triple_identification_ab_stream.json")
facts = load("criteo_stream_facts.json")
stab = load("hedge_horizon_stability.json")
opt = load("hedge_horizon_optimality.json")
clin = load("clinical_replay_power.json")
clin_cells = {c["measurements"]["arm"]: c["measurements"] for c in load("clinical_replay_power_cells.json")["cells"]}
sweep = load("crra_gamma_sweep.json")
trunc = load("real_truncation_mismatch.json")
bake = load("numeraire_bakeoff.json")
N = Reported()
AB = "triple-identification-ab-stream"
HS = "hedge-horizon-stability"
HO = "hedge-horizon-optimality"
CR = "anytime-power-clinical-replay"
GS = "crra-gamma-sweep"
TM = "real-truncation-mismatch"
AGG = "log_anytime_eval"

# %% [markdown]
# ## 1. Triple identification on the A/B stream
#
# The stream is the first 200,000 treatment-arm events of the subsample, in file order. The number of conversions
# up to a horizon is read off the stored log $e$-process at the central null rate: the add-one plug-in bet
# multiplies to the Beta(1,1) mixture likelihood, so $\log\widehat E_t=\log B(S_t+1,t-S_t+1)-S_t\log p_0-(t-S_t)\log(1-p_0)$,
# which fixes $S_t$.
#
# The stored run does not hold the size of the file, the rates over the first 100,000 and the last 50,000 events, or the running rate at
# a first crossing. Those come from `criteo_stream_facts.json`, written by `../reproduce/criteo_stream_facts.py`
# from the public file. The checks below tie its subsample to the stored run: the arm sizes and the conversions.
# The final log $e$-process is checked too; under the add-one bet it depends on the stream only through the counts of
# events and conversions.

# %%
sp.draw_triple_identification_ab(ab, FIG / "triple_identification_ab_stream.pdf")
prov, acfg, pu = ab["provenance"], ab["config"], ab["per_utility"]
gammas = acfg["gammas"]
p0 = prov["central_p0"]
tr = ab["trajectory"]
t_end = tr["horizons"][-1]
log_e_end = tr["per_util"]["log"]["cum_logE_star"][-1]
s = np.arange(t_end + 1)
cand = special.betaln(s + 1, t_end - s + 1) - s * math.log(p0) - (t_end - s) * math.log(1 - p0)
s_end = int(np.argmin(np.abs(cand - log_e_end)))
assert abs(cand[s_end] - log_e_end) < 1e-8 and t_end == acfg["n_events"]
stream_rate = s_end / t_end
print(f"conversions in the first {t_end} events: {s_end} (rate {stream_rate:.4%}); final log E = {log_e_end:.3f}")

N.put(AB, "stream_rate", stream_rate, at="the stream converts at $")
N.put(AB, "arm_rate", prov["realized_treatment_conv_rate"], at="converts at $0.38\\%$ ($")
N.put(AB, "control_rate", prov["realized_control_conv_rate"], at="against the control arm's $")

fsub, fstream = facts["subsample"], facts["stream"]
assert fsub["treatment_rows"] == prov["n_treatment_total"] and fsub["control_rows"] == prov["n_control_total"]
assert fsub["treatment_conversions"] / fsub["treatment_rows"] == prov["realized_treatment_conv_rate"]
assert fsub["control_conversions"] / fsub["control_rows"] == prov["realized_control_conv_rate"]
assert fstream["events"] == t_end and fstream["conversions"] == s_end
assert abs(fstream["final_log_e_at_control_rate"] - log_e_end) < 1e-8
assert fstream["null_multiples_of_control_rate"] == acfg["p0_grid_rel"] and fstream["alpha"] == acfg["alpha"]
assert all(step is not None for step in fstream["first_crossing_by_null_multiple"].values())
print(f"subsample rows {fsub['rows']}, ending at row {fsub['last_row_of_file']} of {facts['file']['rows']}")
N.put(AB, "subsample_stride", fsub["stride"], at="subsample: every $")
N.put(AB, "file_rows_read_millions", fsub["last_row_of_file"] / 1e6, at="th row of the first $")
N.put(AB, "file_rows_millions", facts["file"]["rows"] / 1e6, at="million of the $")
N.put(AB, "rate_first_100000", fstream["first_100000"]["rate"], at="along the file order, from $")
N.put(AB, "rate_last_50000", fstream["last_50000"]["rate"], at="events to $")
N.put(AB, "running_rate_at_last_first_crossing", fstream["to_last_first_crossing"]["rate"],
      at="the running conversion rate ($")
N.put(AB, "null_multiples", acfg["p0_grid_rel"], at=["five base rates $p_0$, at $", "rates $p_0$, at $0.6$, $",
                                                     "at $0.6$, $0.8$, $1$, $", "$0.8$, $1$, $1.25$ and $"])
N.put(AB, "gammas", gammas, at=["with $\\gamma \\in \\{", "with $\\gamma \\in \\{0.25,", "stress test $\\gamma =",
                                "at the convex $\\gamma=", "logarithm and $\\gamma =", "0.25$ cross and $\\gamma =",
                                "= 0.5$ and $\\gamma =", "rates at $\\gamma \\in \\{", "at $\\gamma \\in \\{0.25,",
                                "$\\gamma \\in \\{0.25, 0.5,", "rate: at $\\gamma =", "$e$-process at $\\gamma =",
                                "those at $\\gamma =", "\\DKL(P\\|Q)$ at $\\gamma =", "with the tilt at $\\gamma ="])
N.put(AB, "alpha", acfg["alpha"], at=["$\\log(1/\\alpha)$, $\\alpha =", "\\log(1/\\alpha)$ at $\\alpha ="])

da = [pu[f"gamma_{g:g}"]["bca"]["delta_a"]["mean"] for g in gammas]
db = [pu[f"gamma_{g:g}"]["bca"]["delta_b"]["mean"] for g in gammas]
for g in gammas:
    cells = pu[f"gamma_{g:g}"]
    assert all(x > 0 for x in cells["delta_a_cells"] + cells["delta_b_cells"])
    assert max(abs(a - c) for a, c in zip(cells["delta_a_cells"], cells["delta_c_cells"])) < 1e-15
    assert abs(np.mean(cells["delta_a_cells"]) - cells["bca"]["delta_a"]["mean"]) < 1e-15
N.put(AB, "delta_a_means", da, at=["$\\Delta_a$ averaging $\\{", "averaging $\\{0.00043,", "$\\{0.00043, 0.0031,"])
N.put(AB, "delta_b_means", db, at=["$\\Delta_b$ averaging $\\{", "averaging $\\{0.00058,", "$\\{0.00058, 0.0062,"])
half = pu["gamma_0.5"]["delta_a_cells"]
N.put(AB, "delta_a_half_range", [half[0], half[-1]], at=["$\\Delta_a$ falls from $", "at the smallest $p_0$ to $"])

# The Ville crossing: the log e-process crosses at every null base rate, gamma = 0.25 too, the others at none.
assert pu["log"]["ville_crossing_rate"] == 1.0 and pu["gamma_0.25"]["ville_crossing_rate"] == 1.0
assert pu["gamma_0.5"]["ville_crossing_rate"] == 0.0 and pu["gamma_1.5"]["ville_crossing_rate"] == 0.0
N.put(AB, "final_e_value", math.exp(log_e_end), at="ends the stream at $\\widehat{E} \\approx")
N.put(AB, "largest_null_rate", max(prov["composite_null_p0_grid"]), at="is still above $p_0$ ($")

# One-step growth of the power tilt at the oracle bet, at the stream's rate against the control rate:
# E_P[log(Lambda^k / E_Q[Lambda^k])] = k D(P||Q) - log E_Q[Lambda^k], k = 1/(1 - gamma), relative to D(P||Q).
pc = prov["realized_control_conv_rate"]
kl = stream_rate * math.log(stream_rate / pc) + (1 - stream_rate) * math.log((1 - stream_rate) / (1 - pc))
tilt = []
for g in gammas:
    k = 1 / (1 - g)
    eq = pc * (stream_rate / pc) ** k + (1 - pc) * ((1 - stream_rate) / (1 - pc)) ** k
    tilt.append((k * kl - math.log(eq)) / kl)
print("tilt growth relative to D(P||Q):", [round(x, 3) for x in tilt])
N.put(AB, "tilt_growth_ratios", tilt, at=["control rate this equals $", "at $\\gamma = 0.25$, $-",
                                          "at $\\gamma = 0.5$ and $-"])

# %% [markdown]
# ## 2. The learning-rate horizon-stability gap on M4 Hourly

# %%
sp.draw_hedge_stability(stab, FIG / "hedge_horizon_stability.pdf")
etas = stab["config"]["etas"]
pe = stab["per_eta"]
gaps = [pe[f"{e:g}"]["mean_stability_gap"] for e in etas]
assert all(b > a for a, b in zip(gaps, gaps[1:]))  # monotone increasing in eta
assert stab["argmin"]["mean_gap_argmin_eta"] == f"{etas[0]:g}"
N.put(HS, "etas", etas, at=["for each $\\eta \\in \\{", "for each $\\eta \\in \\{0.1,", "$\\eta \\in \\{0.1, 0.25,",
                            "\\in \\{0.1, 0.25, 0.5,", "\\{0.1, 0.25, 0.5, 0.75,", "0.25, 0.5, 0.75, 1.0,",
                            "0.25, 0.5, 0.75, 1.0, 1.5,", "0.5, 0.75, 1.0, 1.5, 2.0,", "$0.197$ at $\\eta =",
                            "learning rate is $\\eta ="])
N.put(HS, "ci_level", 0.95, at="with block-bootstrap $")
N.put(HS, "gap_smallest_rate", gaps[0], at="horizon-stability}a): $")
N.put(HS, "gap_bayes_rate", pe["1"]["mean_stability_gap"], at="= 0.1$, rising through $")
N.put(HS, "gap_largest_rate", gaps[-1], at="$0.221$ at $\\eta = 1$ to $")
N.put(HS, "argmin_bootstrap_share", stab["argmin"]["bootstrap_argmin_dist"][f"{etas[0]:g}"], at="over series puts $")

# %% [markdown]
# ## 3. The regret-minimizing learning rate on M4 Hourly

# %%
best = sp.draw_hedge_optimality(opt, FIG / "hedge_horizon_optimality.pdf")
real, ctrl = opt["real"], opt["well_specified_control"]
assert best == real["argmin_eta_per_horizon"]
distinct = sorted(set(best), reverse=True)
N.put(HO, "minimizing_rates", distinct, at=["minimizing $\\eta$ falls from $", "falls from $0.75$ through $",
                                           "through $0.5$ and $", "$0.5$ and $0.25$ to $",
                                           "learning rate falls from $", "falls from $0.75$ to $"])
table = {e: np.asarray(v) for e, v in real["mean_regret"].items()}
minimum = np.min(np.vstack(list(table.values())), axis=0)
excess = table["1"] - minimum
assert np.all(excess > 0)  # the Bayesian point minimizes the mean regret at no horizon
N.put(HO, "bayes_excess_first", excess[0], at="exceeds the minimum by $")
N.put(HO, "bayes_excess_later", [excess[1], excess[-1]], at=["on the excess grows from $", "grows from $0.47$ to $"])
N.put(HO, "log_k", real["log_K"], at="exceeds $\\log K =")
assert real["fraction_of_cells_above_logK"]["1"] == 0.0
r1 = real["mean_R_at_eta1_by_horizon"]
N.put(HO, "bayes_mean_regret", [r1[0], r1[-1]], at=["mean $R_1$ rises from $", "rises from $2.13$ to $"])
N.put(HO, "smallest_rate", float(min(table, key=float)), at="while the mean at $\\eta =")
low = table[min(table, key=float)]
N.put(HO, "smallest_rate_regret", [low[0], low[-1]], at=["travels from $", "travels from $5.37$ to $-"])
# The well-specified control: 10 unit-variance Gaussian experts with means evenly spaced from 0 to 4.5.
expert_means = np.linspace(0.0, 4.5, ctrl["n_experts"])
N.put(HO, "control_expert_mean_step", expert_means[1], at="experts with means $0,")
N.put(HO, "control_expert_mean_max", expert_means[-1], at="means $0,0.5,\\dots,")
assert set(ctrl["argmin_eta_per_horizon"]) == {2.0}

# %% [markdown]
# ## 4. The clinical-trial replay
#
# Each stored CRRA series is keyed by the exponent $\gamma$ of the power utility it measures; the run tilted the
# Kelly $e$-process by the exponent recorded in `crra_tilt_convention`. The figure draws $\gamma=1.5$ before
# $\gamma=0.5$.

# %%
assert clin["crra_tilt_convention"] == "E_star ** (1/(1-gamma))"
gamma_of = {f"crra_{g:g}": g for g in sorted(clin["config"]["crra_gammas"], reverse=True)}
key_of = {g: k for k, g in gamma_of.items()}
sp.draw_clinical_replay(clin, gamma_of, FIG / "anytime_power_clinical_replay.pdf")
arms = clin["provenance"]["arms"]
ccfg = clin["config"]
t1 = clin["type_I_error"]["rates"]
pw = clin["anytime_power_at_T"]["Lev+5FU"]
N.put(CR, "rate_obs", arms["Obs"]["recurrence_rate"], at=["recurrence rates (Obs $", "vs.\\ control $"])
N.put(CR, "rate_lev", arms["Lev"]["recurrence_rate"], at=["rates (Obs $0.562$, Lev $", "arm (recurrence $"])
N.put(CR, "rate_lev_5fu", arms["Lev+5FU"]["recurrence_rate"], at=["Lev $0.555$, Lev$+5$-FU $", "arm (recurrence $"])
N.put(CR, "wald_alternative", ccfg["wald_p_star"], at="at a recurrence rate of $")
N.put(CR, "gammas", sorted(gamma_of.values()),
      at=["at $\\gamma \\in \\{", "at $\\gamma \\in \\{0.5,", "mixture $0.035$, $U_{", "$0.035$, $U_{0.5}$ $0.043$, $U_{",
          "for the in-hypothesis $U_{", "Inada-violating $U_{", "ranks above the $\\gamma =", "of $0.997$ the $\\gamma ="])
N.put(CR, "alpha", ccfg["alpha"], at="e-to-rejection at $\\alpha =")
N.put(CR, "type_i_kelly", t1["kelly"], at="is below $\\alpha$: Kelly $")
N.put(CR, "type_i_wald", t1["wald"], at="Kelly $0.035$, Wald $")
N.put(CR, "type_i_mixture", t1["vw"], at="Wald $0.040$, mixture $")
N.put(CR, "type_i_u05", t1[key_of[0.5]], at="$0.035$, $U_{0.5}$ $")
N.put(CR, "type_i_u15", t1[key_of[1.5]], at="$0.043$, $U_{1.5}$ $")
assert all(v < ccfg["alpha"] for v in t1.values())
N.put(CR, "power_kelly", pw["kelly"], at="attains anytime power $")
N.put(CR, "power_u05", pw[key_of[0.5]], at="clinical-replay}), against $")
N.put(CR, "power_u15", pw[key_of[1.5]], at="in-hypothesis $U_{0.5}$ and $")
assert pw["kelly"] == pw["vw"]
assert clin["trajectory"]["Lev+5FU"]["tests"]["kelly"] == clin["trajectory"]["Lev+5FU"]["tests"]["vw"]
N.put(CR, "margin", pw["kelly"] - pw[key_of[0.5]], at="in-hypothesis comparator is $")
log_ref = sweep["reference_log"]["power"]
sweep_half = sweep["armA_tilt"]["0.5"]["power"]
N.put(CR, "sweep_log_reference", log_ref, at="a log reference of $")
N.put(CR, "sweep_half_power", sweep_half, at="= 0.5$ comparator attains $")
N.put(CR, "sweep_margin", log_ref - sweep_half, at="a margin of about $")
lev = clin_cells["Lev"]
N.put(CR, "lev_effect_size", lev["effect_size"], at="the arm with effect size $-")
N.put(CR, "lev_ttr_kelly", lev["tests"]["kelly"]["rej_time_mean"], at="for the Kelly test (mean $")
N.put(CR, "lev_ttr_wald", lev["tests"]["wald"]["rej_time_mean"], at="mis-specified Wald (mean $")
eff = clin_cells["Lev+5FU"]
N.put(CR, "effect_ttr_wald", eff["tests"]["wald"]["rej_time_mean"], at="than the Kelly test ($")
N.put(CR, "effect_ttr_kelly", eff["tests"]["kelly"]["rej_time_mean"], at="test ($59.6$ against $")
N.put(AGG, "effect_ttr", [eff["tests"]["wald"]["rej_time_mean"], eff["tests"]["kelly"]["rej_time_mean"]],
      at=["the Kelly $e$-process ($", "($59.6$ against $"])
N.put(CR, "bakeoff_wald_kelly", bake["headline"]["wald_correct_vs_kelly_max_abs_power_diff"], at="coincide exactly, to $")

# %% [markdown]
# ## 5. Anytime power across the CRRA family

# %%
sp.draw_crra_sweep(sweep, FIG / "crra_gamma_sweep.pdf")
arm_a = {v["gamma"]: v for v in sweep["armA_tilt"].values()}
arm_b = {v["gamma"]: v for v in sweep["armB_fraction"].values()}
grid = sorted(arm_a)
assert len(grid) == 19 and grid == sorted(arm_b)
band = (max(g for g in grid if g < 1), min(g for g in grid if g > 1))
N.put(GS, "grid", grid, at=["-1,\\allowbreak -", "-0.5,\\allowbreak -", "-0.25,\\allowbreak -", "0,\\allowbreak",
                           "0.1,\\allowbreak", "\\dots,\\allowbreak", "0.8,\\allowbreak", "0.85,\\allowbreak",
                           "1.15,\\allowbreak", "1.25,\\allowbreak"])
N.put(GS, "excluded_band", list(band), at=["2\\}$, skipping the band $", "the band $0.85<\\gamma<",
                                          "the unmeasured band $", "band $0.85<\\gamma<"])
cap = max(abs(v["lambda"]) for v in arm_b.values() if not v["lambda_interior"])
first_capped = min(g for g, v in arm_b.items() if not v["lambda_interior"])
N.put(GS, "leverage_cap", cap, at=["leverage cap $|\\lambda|\\le", "leverage cap $|\\lambda|="])
N.put(GS, "first_capped_gamma", first_capped, at=["of panel (b) from $\\gamma=", "construction. From $\\gamma =",
                                                 "flat from $\\gamma="])
# The caption states a bound: power within 0.015 of the log value on [-2, 0]. The notebook checks the bound and
# records it at the printed precision; the largest distance on the grid is printed below.
dist = max(log_ref - arm_a[g]["power"] for g in grid if -2 <= g <= 0)
bound = 0.015
assert dist <= bound
print(f"largest distance from the log value on [-2, 0]: {dist:.4f} (bound {bound})")
N.put(GS, "near_log_bound", bound, at="power stays within $")
N.put(GS, "ci_level", 0.95, at="shaded in gray and $")
N.put(GS, "log_reference", log_ref, at="a log reference of $")
N.put(GS, "arm_a_minus_2", arm_a[-2.0]["power"], at="crra-gamma-sweep}a) reads $")
N.put(GS, "arm_a_minus_1", arm_a[-1.0]["power"], at="$0.983$ at $\\gamma = -2$, $")
flat = [g for g in grid if arm_a[g]["power"] == log_ref]  # the grid points that read the log reference
assert flat == [g for g in grid if min(flat) <= g <= max(flat)]  # one contiguous run
N.put(GS, "arm_a_flat", log_ref, at="at $\\gamma = -1$ and $")
N.put(GS, "arm_a_flat_range", [min(flat), max(flat)], at=["$0.997$ from $\\gamma = -", "from $\\gamma = -0.5$ to $"])
seq = [g for g in grid if max(flat) < g < band[0]]
N.put(GS, "arm_a_tail_gammas", seq + [0.85],
      at=["then $0.987$ at $\\gamma =", "= 0.3$, $0.952$ at $", "$0.952$ at $0.4$, $0.748$ at $", "$0.748$ at $0.5$, $0.365$ at $",
          "$0.365$ at $0.6$, $0.150$ at $", "$0.150$ at $0.7$ and $0.090$ at $", "and $0.090$ at $0.8$. At $"])
N.put(GS, "arm_a_tail_power", [arm_a[g]["power"] for g in seq],
      at=["= -0.5$ to $0.2$, then $", "at $\\gamma = 0.3$, $", "= 0.3$, $0.952$ at $0.4$, $",
          "$0.4$, $0.748$ at $0.5$, $", "$0.5$, $0.365$ at $0.6$, $", "$0.150$ at $0.7$ and $"])
N.put(GS, "arm_a_last", arm_a[0.85]["power"], at="excluded band, it reads $")
above = 0.98
upper = max(g for g in grid if all(arm_a[h]["power"] > above for h in grid if h <= g))  # the run from -2 above 0.98
inside = [arm_a[g]["power"] for g in grid if g <= upper]
N.put(GS, "arm_a_above", floor_to(min(inside), 2), at="Power stays above $")
N.put(GS, "arm_a_above_range_end", upper, at="for $-2\\le\\gamma \\le")
N.put(GS, "exponent_at_end", arm_a[upper]["beta"], at="lies between $1/3$ and $")
at_most = 0.15
lower = min(g for g in grid if all(arm_a[h]["power"] <= at_most for h in grid if h >= g))  # the tail at or below 0.15
tail = [arm_a[g]["power"] for g in grid if g >= lower]
N.put(GS, "arm_a_at_most", max(tail), at="$1.43$, and is at most $")
N.put(GS, "arm_a_at_most_from", lower, at="every tested $\\gamma$ in $[")
b_seq = [0.4, 0.5, 0.6, 0.7]
N.put(GS, "arm_b_log", sweep["reference_log"]["armB_power"], at="crra-gamma-sweep}b) reads $")
N.put(GS, "arm_b_gammas", b_seq, at=["then $0.945$ at $\\gamma =", "= 0.4$, $0.822$ at $", "$0.822$ at $0.5$, $0.560$ at $",
                                    "$0.560$ at $0.6$ and $0.340$ at $", "at $0.7$. From $\\gamma ="])
N.put(GS, "arm_b_power", [arm_b[g]["power"] for g in b_seq],
      at=["$1.000$ at log, then $", "at $\\gamma = 0.4$, $", "= 0.4$, $0.822$ at $0.5$, $", "$0.560$ at $0.6$ and $"])

# Where the uncapped CRRA-optimal bet of the betting-fraction arm reaches the cap: the bet maximizes
# E[U_gamma(1 + lambda (u - 1/2))] under the paired-difference law of the colon stream, whose no-bankruptcy bound is 2.
pa = sweep["provenance"]["arms"]["Lev+5FU"]["rate"]
pb = sweep["provenance"]["arms"]["Obs"]["rate"]
law = np.array([pb * (1 - pa), pa * pb + (1 - pa) * (1 - pb), pa * (1 - pb)])
y = np.array([0.0, 0.5, 1.0]) - 0.5


def crra_bet(gamma: float) -> float:
    def obj(lam: float) -> float:
        w = np.maximum(1.0 + lam * y, 1e-12)
        return float(np.sum(law * w ** gamma / gamma))
    a, b = -2.0 + 1e-9, 2.0 - 1e-9
    r = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - r * (b - a), a + r * (b - a)
    for _ in range(300):
        if obj(c) < obj(d):
            a = c
        else:
            b = d
        c, d = b - r * (b - a), a + r * (b - a)
    return 0.5 * (a + b)


assert abs(crra_bet(0.5) - arm_b[0.5]["lambda"]) < 1e-6  # the stored interior optimum, recovered
lo, hi = 0.7, 0.8
assert abs(crra_bet(lo)) < cap < abs(crra_bet(hi))
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if abs(crra_bet(mid)) < cap else (lo, mid)
print(f"the CRRA-optimal bet reaches the cap {cap} at gamma = {0.5 * (lo + hi):.4f}")
N.put(GS, "cap_crossing_gamma", 0.5 * (lo + hi), at="the cap near $\\gamma=")
N.put(GS, "log_meets_reference", abs(arm_a[0.0]["power"] - log_ref), at="the log reference to $")
type_i = [v["type_I"] for v in arm_a.values()] + [v["type_I"] for v in arm_b.values()]
N.put(GS, "max_type_i", max(type_i), at="anytime type-I error is $")
N.put(GS, "alpha", sweep["config"]["alpha"], at="at the nominal $\\alpha =")

# %% [markdown]
# ## 6. The truncation mismatch on real streams

# %%
sp.draw_truncation(trunc, FIG / "real_truncation_mismatch.pdf")
tcfg = trunc["config"]
dsg = trunc["defect_by_stream_by_gamma"]
nonlog_g = sorted(g for g in tcfg["gammas"] if g != 0)
N.put(TM, "gammas", [g for g in nonlog_g if g > 0],
      at=["at $\\gamma\\in\\{-1,0,", "at $\\gamma\\in\\{-1,0,0.25,", "$\\gamma\\in\\{-1,0,0.25,0.5,",
          "\\gamma\\in\\{-1,0,0.25,0.5,0.75,"])
N.put(TM, "leverage_cap", tcfg["pi_cap"], at="leverage cap $|\\pi^*| \\le")
N.put(TM, "null_level", 0.05, at="line at $1$ is the $p <")
series = ["fx_eurusd", "fx_usdjpy", "m4_hourly"]
ratios = [dsg[s][f"{g:g}"]["rel_max"] / dsg[s][f"{g:g}"]["null_mean"] for s in series for g in nonlog_g]
pvals = [dsg[s][f"{g:g}"]["p"] for s in series for g in nonlog_g]
assert len(ratios) == 15 and max(pvals) == min(pvals) == 1 / (tcfg["n_perm"] + 1)
N.put(TM, "ratio_min", min(ratios), at="bottom), at $")
N.put(TM, "p_floor", 1 / (tcfg["n_perm"] + 1), at="every one at the $p =")
colon = [dsg["colon"][f"{g:g}"] for g in nonlog_g]
assert all(c["rel_max"] < c["null_q95"] for c in colon)
N.put(TM, "colon_readings", [min(c["rel_max"] for c in colon), max(c["rel_max"] for c in colon)],
      at=["its $5$ readings, between $", "$3\\times10^{-3}$ and $"])
colon_ratio = [c["rel_max"] / c["null_mean"] for c in colon]
N.put(TM, "colon_ratio", [min(colon_ratio), max(colon_ratio)], at=["they sit at $", "sit at $1.79$--$"])
N.put(TM, "colon_p", float(np.median([c["p"] for c in colon])), at="null mean with $p \\approx")
visit_blocks = fsub["visit_rate_by_block"]
assert visit_blocks[-1] == max(visit_blocks)
N.put(TM, "criteo_visit_rate_rise", [min(visit_blocks), visit_blocks[-1]],
      at=["with a visit rate that rises from $", "rises from $0.024$ to $"])

# %% [markdown]
# ## 7. The summaries against the per-cell rows
#
# The clinical replay, the CRRA sweep and the truncation mismatch each stored one row per cell beside the summary.
# Copied values must agree exactly; the pooled time to rejection is recomputed to within 1e-12.

# %%
def same(a, b) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def stored_rows(name: str) -> list[dict]:
    stamps = ("schema_version", "run_mode")
    return [{k: v for k, v in r.items() if k not in stamps} for r in load(name)["cells"]]


# The clinical replay: one row per arm.
clin_rows = stored_rows("clinical_replay_power_cells.json")
assert same({p["cell_id"]: p for p in clin["per_cell"]},
            {r["cell_id"]: {"cell_id": r["cell_id"], "arm": r["measurements"]["arm"], "regime": r["measurements"]["regime"],
                            "effect_size": r["measurements"]["effect_size"],
                            "kelly_power": r["measurements"]["tests"]["kelly"]["power_at_T"]} for r in clin_rows})
for r in clin_rows:
    m = r["measurements"]
    tests = m["tests"]
    assert m["p0"] == clin["provenance"]["null_p0"] and m["arm_recurrence_rate"] == arms[m["arm"]]["recurrence_rate"]
    assert same(clin["trajectory"][m["arm"]], {"regime": m["regime"],
                                               "tests": {k: t["power_path"] for k, t in tests.items()}})
    if m["regime"] == "null":
        assert same(t1, {k: t["rej_rate"] for k, t in tests.items()})
    else:
        assert same(clin["anytime_power_at_T"][m["arm"]], {k: t["power_at_T"] for k, t in tests.items()})
treated = [r["measurements"]["tests"] for r in clin_rows if r["measurements"]["regime"] == "treatment"]
for k, v in clin["time_to_rejection_mean"].items():
    vals = [t[k]["rej_time_mean"] for t in treated if not math.isnan(t[k]["rej_time_mean"])]
    assert abs(v - float(np.mean(vals))) <= 1e-12

# The CRRA sweep: one row per gamma in each arm.
sweep_rows = stored_rows("crra_gamma_sweep_cells.json")
assert same({r["cell_id"]: r for r in sweep["per_cell"]}, {r["cell_id"]: r for r in sweep_rows})
for r in sweep_rows:
    m = r["measurements"]
    if m["arm"] == "A_tilt":
        v = sweep["armA_tilt"][f"{m['gamma']:g}"]
        assert all(same(v[k], m[mk]) for k, mk in (("gamma", "gamma"), ("beta", "beta"), ("power", "power"),
                                                   ("power_ci95", "power_ci95"), ("type_I", "type_I"),
                                                   ("ttr_mean", "ttr_mean")))
    else:
        v = sweep["armB_fraction"][f"{m['gamma']:g}"]
        assert all(same(v[k], m[k]) for k in ("gamma", "lambda", "power", "power_ci95", "type_I"))
assert len(sweep_rows) == len(sweep["armA_tilt"]) + len(sweep["armB_fraction"])

# The truncation mismatch: one row per stream and gamma.
trunc_rows = stored_rows("real_truncation_mismatch_cells.json")
assert same({r["cell_id"]: r for r in trunc["per_cell"]}, {r["cell_id"]: r for r in trunc_rows})
for r in trunc_rows:
    m = r["measurements"]
    d = dsg[m["stream"]][f"{m['gamma']:g}"]
    assert all(same(d[k], m[mk]) for k, mk in (("rel_max", "rel_defect_max"), ("null_mean", "perm_null_mean"),
                                               ("null_q95", "perm_null_q95"), ("p", "perm_pvalue"),
                                               ("roundoff", "at_float64_roundoff"), ("l1_max", "l1_defect_max")))
assert len(trunc_rows) == sum(len(v) for v in dsg.values())
print(f"clinical replay {len(clin_rows)}, CRRA sweep {len(sweep_rows)}, truncation mismatch {len(trunc_rows)} rows "
      "agree with their summaries")

# %% [markdown]
# ## 8. Counts and settings the text prints as whole numbers
#
# The stream lengths, sample sizes and counts of the six studies, read from the stored results. Where the text
# bounds a number ("by less than"), the bound is the smallest power of ten above the stored value. Some counts are
# spelled out in words; they are recorded with the words printed before them.

# %%
N.put(AB, "subsample_rows", fsub["rows"], at="read through a $")
N.put(AGG, "ab_subsample_rows", fsub["rows"], at="testing study runs on a $")
N.put(AB, "stream_events", acfg["n_events"], at=["the stream is the first $", "per-step average over the $"])
N.put(AB, "treatment_events", fsub["treatment_rows"], at="of the subsample's $")
N.put(AB, "first_window_events", fstream["first_100000"]["events"], at="over the first $")
N.put(AB, "last_window_events", fstream["last_50000"]["events"], at="over the last $")
crossing = fstream["first_crossing_by_null_multiple"]
N.put(AB, "first_crossing_smallest_null", crossing[f"{min(acfg['p0_grid_rel']):g}"],
      at="first crossing comes at step $")
N.put(AB, "first_crossing_largest_null", crossing[f"{max(acfg['p0_grid_rel']):g}"], at="smallest $p_0$ and at step $")
# The e-process tilted toward gamma = 0.25 crosses at every base rate, as the stored run records. At the control
# rate its stored path on the grid of horizons stays below log(1/alpha) before that crossing and is above it after.
tilted_crossing = fstream["first_crossing_by_null_multiple_gamma_0.25"]
assert all(step is not None for step in tilted_crossing.values()) and pu["gamma_0.25"]["ville_crossing_rate"] == 1.0
at_control = tilted_crossing["1"]
grid_h = ab["trajectory"]["horizons"]
grid_path = ab["trajectory"]["per_util"]["gamma_0.25"]["cum_logE_U"]
threshold = math.log(1 / acfg["alpha"])
assert ab["provenance"]["central_p0"] == prov["realized_control_conv_rate"]
assert all(v < threshold for h, v in zip(grid_h, grid_path) if h < at_control)
assert next(v for h, v in zip(grid_h, grid_path) if h >= at_control) >= threshold
N.put(AB, "tilted_crossing_rates", len(tilted_crossing), at="also crosses at all ")
N.put(AB, "tilted_first_crossing_range", [min(tilted_crossing.values()), max(tilted_crossing.values())],
      at="between steps $")

N.put(HS, "series", stab["config"]["n_series"], at=["uses the first $", "learning rate $\\eta$ over the $"])
N.put(HS, "experts", len(stab["provenance"]["experts"]), at="order of the file, with a $")
N.put(HS, "burn_in", stab["config"]["burn_in"], at="burn-in of $")
N.put(HS, "largest_rate", etas[-1], at="$0.230$ at $\\eta = ")

N.put(HO, "horizons", real["horizons"], at="horizon grid $T \\in \\{")
N.put(HO, "series", real["n_series"], at=["horizon grows. Of the $", "best fixed expert over the $"])
N.put(HO, "series_minimizer_moves", real["series_whose_argmin_moves"], at="$200$ series, $")
N.put(HO, "first_horizons", real["horizons"][:2], at=["at no horizon. At $T=", "nats; from $T="])
N.put(HO, "bayes_minimizes_some_horizon", real["eta1_is_argmin_at_any_horizon_series"], at="at some horizon in $")
N.put(HO, "bayes_minimizes_every_horizon", real["eta1_is_argmin_at_every_horizon_series"], at="at every horizon in $")
stable = real["stable_argmin_distribution"]
top_rate = max(opt["config"]["etas"])
N.put(HO, "series_minimizer_fixed", real["series_with_stable_argmin"], at="Among the $")
N.put(HO, "most_concentrating_rate", top_rate, at="concentrating rate swept, $\\eta=")
N.put(HO, "fixed_at_most_concentrating", stable[f"{top_rate:g}"], at="$\\eta=5$, takes $")
N.put(HO, "fixed_at_bayes", stable["1"], at="the Bayesian point takes $")
N.put(HO, "series_by_horizon", real["n_series"] * len(real["horizons"]), at=["(b) the share of the $",
                                                                             "this data. Across the $"])
above_log_k = [v for k, v in real["fraction_of_cells_above_logK"].items() if k != "1"]
N.put(HO, "percent_above_log_k", [100 * min(above_log_k), 100 * max(above_log_k)],
      at=["2.303$, against $", "against $37$ to $"])
N.put(HO, "real_minimizing_rate_count", len(real["argmin_eta_distinct_values"]), at="on the real streams it takes ")
N.put(HO, "control_series", ctrl["n_series"], at="well-specified panel, $")
N.put(HO, "control_length", max(ctrl["horizons"]), at="series of length $")
N.put(HO, "control_experts", ctrl["n_experts"], at="drawn from the first of ")
N.put(HO, "control_horizons", ctrl["horizons"], at="horizons of its grid, $T\\in\\{")
N.put(HO, "control_horizon_count", len(ctrl["horizons"]), at="$\\eta=2$ at all ")

N.put(CR, "patients", clin["provenance"]["n_patients_total"], at="moertel1990levamisole} ($")
N.put(CR, "replays", ccfg["n_seeds"], at="for each arm we draw $")
N.put(CR, "replay_patients", ccfg["horizon"], at="replay streams of $")
paths = clin["trajectory"]["Lev+5FU"]["tests"]
leads = np.asarray(paths["kelly"]) > np.max([paths[k] for k in gamma_of], axis=0)
lead_from = next(t for t in range(leads.size) if leads[t:].all()) + 1  # patients are counted from 1
N.put(CR, "log_leads_from", lead_from, at="CRRA baselines from $")

scfg = sweep["config"]
N.put(GS, "arm_a_replays", scfg["n_seeds"], at=["arm A draws $", "normal-approximation bands over the $"])
N.put(GS, "arm_a_patients", scfg["horizon"], at="fresh replay streams of $")
N.put(GS, "arm_b_replays", scfg["n_seeds_b"], at="Observation), with $")
N.put(GS, "arm_b_pairs", scfg["horizon_b"], at="replays at its horizon of $")
N.put(GS, "gamma_values", len(grid), at=["both arms run on the ", "both arms and all "])
N.put(GS, "exponent_at_lowest_gamma", arm_a[min(grid)]["beta"], at="lies between $")
N.put(GS, "exponent_floor_below_one", math.floor(min(arm_a[g]["beta"] for g in grid if 0.7 <= g < 1)),
      at="where the exponent exceeds $")

tstreams = trunc["provenance"]["streams"]
N.put(TM, "horizon", tcfg["horizon"], at="at the horizon $T=")
N.put(TM, "volatility_window", tcfg["vol_window"], at="over the previous $")
N.put(TM, "fx_steps", [tstreams["fx_eurusd"]["n_steps"], tstreams["fx_usdjpy"]["n_steps"]],
      at="EUR/USD and USD/JPY ($")
N.put(TM, "m4_steps", tstreams["m4_hourly"]["n_steps"], at="concatenated ($")
drift = max(v["kernel_drift_before_renorm"] for k, v in tstreams.items() if k != "criteo")
N.put(TM, "normalization_change_bound", 10.0 ** math.ceil(math.log10(drift)), at="by less than $")
N.put(TM, "regime_states", tcfg["n_states"], at="discretized to $K=")
N.put(TM, "bins", tcfg["n_bins"], at="states and $B=")
N.put(TM, "bin_share", 1 / tcfg["n_bins"], at="visit rate is below $")
N.put(TM, "shuffles", tcfg["n_perm"], at=["compared with $", "floor of a $"])
N.put(TM, "nonlog_readings", len(ratios), at="All $")
N.put(TM, "ratio_max", max(ratios), at="$11.7$ to $")
N.put(TM, "colon_patients", tstreams["colon"]["n_steps"], at="the colon trial ($n = ")
N.put(TM, "colon_readings_count", len(colon), at="and none of its $")
N.put(TM, "colon_readings_above_null", sum(c["rel_max"] >= c["null_q95"] for c in colon),
      at="exists there to find, and ")
N.put(TM, "criteo_runs", fsub["treatment_runs"], at="blocks of the treatment arm, ")
N.put(TM, "criteo_rows", fsub["rows"], at="seven runs in $")

# %%
N.write(RES / "numbers_real_streams.json")
print(json.dumps(N.groups, indent=1)[:800])
