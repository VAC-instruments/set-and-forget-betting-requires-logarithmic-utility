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
# # Cover's universal portfolio, the Kelly e-process, and the plug-in growth rate
#
# Two studies on binary streams.
#
# 1. **Finite-sample regret.** On 11 streams (UCI Wine and Iris one-vs-rest, OpenML Balance-Scale and Pima
#    Diabetes, three synthetic Bernoulli streams), the regret of Cover's universal portfolio over the grid
#    $\{k/100: k=1,\dots,99\}$, of the Kelly $e$-process with the add-one plug-in, of the uniform-mixture $e$-value
#    and of Hedge, all against the best constant-rebalanced portfolio on the grid in hindsight.
# 2. **Growth-rate convergence.** On five Beta-Binomial families, the gap
#    $g(T)=\mathbb E\,|T^{-1}\log\widehat E_T-D_{\mathrm{KL}}|$ of the plug-in Kelly $e$-process against the null
#    $\mathrm{Ber}(1/2)$.
#
# The notebook reads `../results/universal_portfolio_regret.json` (per-stream summaries and the full regret paths
# at the stream's original order), `../results/growth_rate_convergence.json` (per-family rows) and, for the growth
# rate of the oracle bet, `../results/rigidity_diagnostics.json`. It draws the two figures and records the numbers
# in `../results/numbers_universal_portfolio.json`.
#
# Several numbers are deterministic functions of the stored values rather than stored values: how far the running
# frequency of ones lies from one half along each path, the terminal gap for other grid sizes, and the central-limit
# fluctuation and the expected regret of the plug-in under each family's law of $p$. Each is computed below from the
# same inputs.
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
from scipy import integrate, special, stats

import portfolio_plots as pp
from reported import Reported, ceil_to, floor_to

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

up = json.loads((RES / "universal_portfolio_regret.json").read_text())
gro = json.loads((RES / "growth_rate_convergence.json").read_text())
diag = json.loads((RES / "rigidity_diagnostics.json").read_text())
N = Reported()
CK = "cover-kelly-finite-sample-regret"
GR = "gro-growth-rate-convergence"
AGG = "log_anytime_eval"  # the opening summary of the evaluation supplement

# %% [markdown]
# ## 1. Universal-portfolio regret (figure)

# %%
pp.draw_universal_portfolio_regret(up, FIG / "universal_portfolio_regret.pdf")

ds = up["datasets"]
K = 99  # interior grid points k/100, k = 1..99
grid_ends = [1 / (K + 1), K / (K + 1)]
log_k = math.log(K)
grid_gap = math.log((K + 1) / K)
synthetic = [n for n in ds if n.startswith("Synth-Ber-")]
class_ordered = [n for n in ds if n.startswith(("UCI-", "OpenML-BalanceScale"))]
interior = [n for n in ds if n not in class_ordered]
assert len(ds) == 11 and len(class_ordered) == 7
etas = sorted(float(e) for e in ds[synthetic[0]]["hedge_regret_at_T_mean"])
p_synth = sorted(float(n.split("-")[-1]) for n in synthetic)

N.put(CK, "synthetic_rates", p_synth, at=["Bernoulli at $p \\in \\{", "streams at $p \\in \\{"])
N.put(CK, "hedge_rates", etas, at="and Hedge at $\\eta \\in \\{")
N.put(CK, "hedge_rates_drawn", [etas[0], etas[-1]], at=["curves are Hedge at $\\eta=", "at $\\eta=0.5$ and $\\eta="])
N.put(CK, "grid_gap_caption", grid_gap, at="about $\\log((K+1)/K)\\approx")

# %% [markdown]
# ## 2. Regret along each path
#
# The paths are stored at every step. The add-one Kelly $e$-process has terminal log-wealth
# $t\log2+\log B(S_t+1,t-S_t+1)$, a function of $|S_t-t/2|$ alone, so the number of ones $S_t$ is read off the
# stored Kelly path up to the relabelling $S\leftrightarrow t-S$. Every quantity below is symmetric under that
# relabelling: $\hat p_t(1-\hat p_t)$ with $\hat p_t=S_t/t$, and whether $\hat p_t$ lies in $[0.2,0.8]$.

# %%
def half_count_deviation(paths: dict) -> tuple[np.ndarray, np.ndarray]:
    """|S_t - t/2| at every step, read from the Kelly path (exact match at every step)."""
    t = np.asarray(paths["T"], dtype=int)
    kelly_lw = np.asarray(paths["crp_best_at_t"]) - np.asarray(paths["kelly_regret_path"])
    dev = np.empty(t.size)
    for i, (tt, v) in enumerate(zip(t, kelly_lw)):
        s = np.arange(tt + 1)
        cand = tt * math.log(2) + special.betaln(s + 1, tt - s + 1)
        j = int(np.argmin(np.abs(cand - v)))
        assert abs(cand[j] - v) < 1e-8, (tt, cand[j] - v)
        dev[i] = abs(j - tt / 2)
    return t, dev


lo_freq, hi_freq = 0.2, 0.8
worst = 0.0
peaks, path_gap, slopes, final_regret, t_star, terminal = {}, {}, {}, {}, {}, {}
for name, d in ds.items():
    paths = d["paths_orig"]
    t, dev = half_count_deviation(paths)
    pq = 0.25 - (dev / t) ** 2  # p_hat (1 - p_hat)
    p_far = 0.5 + dev / t  # the larger of p_hat and 1 - p_hat
    cover = np.asarray(paths["cover_regret_path"])
    with np.errstate(divide="ignore", invalid="ignore"):
        asym = 0.5 * np.log(t / (2 * math.pi * pq)) - grid_gap
    sel = (t >= 12) & (p_far <= hi_freq)
    worst = max(worst, float(np.max(np.abs(cover[sel] - asym[sel]))))
    peaks[name] = float(cover.max())
    path_gap[name] = float(np.max(cover - np.asarray(paths["kelly_regret_path"])))
    slopes[name] = d["cover_loglog_slope"]
    final_regret[name] = d["cover_regret_at_T_mean"]
    # Horizon at which the asymptotic value at the final frequency would reach log K.
    t_star[name] = 2 * math.pi * pq[-1] * math.exp(2 * (log_k + grid_gap))
    terminal[name] = (int(t[-1]), int(round(t[-1] / 2 + dev[-1])))

print(f"largest distance from the asymptotic value (t >= 12, interior frequency): {worst:.4f} nats")
N.put(CK, "slope_range", [min(slopes.values()), max(slopes.values())],
      at=["is in the range $[-", "is in the range $[-0.002,"])
N.put(CK, "interior_frequency", [lo_freq, hi_freq], at=["$\\hat p_t$ lies between $", "lies between $0.2$ and $"])
N.put(CK, "distance_from_asymptotic_value", ceil_to(worst, 2), at="regret tracks, to within $")
N.put(CK, "asymptotic_rate", 0.5, at="the regret rises by about $")  # the 1/2 of (1/2) log T
interior_slopes = [slopes[n] for n in interior]
N.put(CK, "interior_slopes", [min(interior_slopes), max(interior_slopes)],
      at=["and the fitted slopes are $", "fitted slopes are $0.22$--$"])
ordered_peaks = [peaks[n] for n in class_ordered]
N.put(CK, "opening_run_peak", [min(ordered_peaks), max(ordered_peaks)],
      at=["the regret to between $", "to between $3.1$ and $"])
N.put(CK, "log_k", log_k, at="the bound $\\log K \\approx")
ordered_slopes = [slopes[n] for n in class_ordered]
N.put(CK, "class_ordered_slopes", [min(ordered_slopes), max(ordered_slopes)],
      at=["slopes lie between $-", "lie between $-0.002$ and $"])
N.put(CK, "final_regret", [min(final_regret.values()), max(final_regret.values())],
      at=["final regret runs from $", "the shortest streams to $"])
N.put(CK, "horizon_to_reach_log_k", [min(t_star.values()), max(t_star.values())],
      at=["$T$ between $", "$1.2\\times 10^{4}$ and $"])

# %% [markdown]
# ## 3. The Kelly e-process and Cover's portfolio differ only through the grid
#
# At the end of every stream, the Kelly regret exceeds Cover's by the same constant. For other grid sizes $K$ the
# terminal gap is recomputed from the stream's final counts $(T,S_T)$: Cover's terminal log-wealth is
# $\log\frac1K\sum_k(2p_k)^S(2(1-p_k))^{T-S}$ with $p_k=k/(K+1)$, and the add-one Kelly terminal log-wealth is
# $T\log2+\log B(S+1,T-S+1)$. Both depend on the stream only through these counts, and both are symmetric under
# $S\leftrightarrow T-S$.

# %%
gaps = [d["kelly_regret_at_T_mean"] - d["cover_regret_at_T_mean"] for d in ds.values()]
assert max(gaps) - min(gaps) < 5e-13  # the same constant on all 11 streams, to 12 decimal places
N.put(CK, "terminal_gap", float(np.mean(gaps)), at="regret exceeds Cover's by $")
N.put(CK, "grid_gap_k99", grid_gap, at="which at $K = 99$ is $")


def terminal_gap(kk: int, t_len: int, s: int) -> float:
    pk = np.arange(1, kk + 1) / (kk + 1)
    cover_lw = special.logsumexp(s * np.log(2 * pk) + (t_len - s) * np.log(2 * (1 - pk))) - math.log(kk)
    kelly_lw = t_len * math.log(2) + special.betaln(s + 1, t_len - s + 1)
    return float(cover_lw - kelly_lw)


sweep_k = [49, 99, 199, 499, 999, 1999]
sweep_gap, sweep_dev = [], 0.0
for kk in sweep_k:
    g = [terminal_gap(kk, t_len, s) for t_len, s in terminal.values()]
    sweep_gap.append(float(np.median(g)))
    sweep_dev = max(sweep_dev, max(abs(x - math.log((kk + 1) / kk)) for x in g))
# At the paper's grid the recomputed gap is the stored one.
assert abs(sweep_gap[sweep_k.index(K)] - float(np.mean(gaps))) < 1e-9
print("terminal gap by grid size, median over the 11 streams:", dict(zip(sweep_k, [round(x, 6) for x in sweep_gap])),
      f"largest distance of a stream's gap from log((K+1)/K): {sweep_dev:.3e}")
N.put(CK, "grid_sweep_gaps", sweep_gap,
      at=["999, 1999\\}$ give $", "give $0.0202$, $", "$0.0202$, $0.0101$, $", "$0.0101$, $0.0050$, $",
          "$0.0050$, $0.0020$, $", "$0.0020$, $0.0010$ and $"])
N.put(CK, "grid_sweep_deviation", sweep_dev, at="and $0.0005$, each within $")
N.put(CK, "grid_outermost_points", grid_ends, at=["grid's outermost points, $", "points, $0.01$ and $"])
ordered_path_gap = max(path_gap[n] for n in class_ordered)
N.put(CK, "largest_path_gap", ordered_path_gap, at="$e$-process's by up to $")

best_vs_p = max(abs(ds[n]["p_best_crp"] - float(n.split("-")[-1])) for n in synthetic)
N.put(CK, "best_grid_point_within", best_vs_p, at="is consistently within $")

# The opening summary of the evaluation supplement repeats four of these numbers.
N.put(AGG, "log_k_rounded", log_k, at="below the $\\log K\\approx")
N.put(AGG, "interior_frequency", [lo_freq, hi_freq], at=["frequency of ones lies between $", "lies between $0.2$ and $"])
N.put(AGG, "slope_range", [min(slopes.values()), max(slopes.values())],
      at=["on $\\log T$ ranges from $-", "ranges from $-0.002$ to $"])
N.put(AGG, "final_regret", [min(final_regret.values()), max(final_regret.values())],
      at=["and its final value from $", "value from $2.33$ to $"])

# %% [markdown]
# ## 4. Growth-rate convergence (figure)

# %%
pp.draw_growth_rate_convergence(gro, FIG / "growth_rate_convergence.pdf")
fams = {f["name"]: f for f in gro["families"]}
order = ["Beta(1,1)", "Beta(2,1)", "Beta(1,2)", "Beta(5,5)", "Beta(0.5,0.5)"]
assert list(fams) == order

# The growth-rate row of the table of checks: the oracle bet's relative error at the largest p.
oracle = {r["p"]: r for r in diag["growth_rate"]["rows"]}
N.put(GR, "oracle_relative_error", max(r["relative_error"] for r in oracle.values()),
      at=["\\mathrm{Ber}(1/2))$ to $\\le", "of $4\\%$ to $5\\%$. The $"])
N.put(GR, "ci_level", 0.95, at="bands are BCa-bootstrap")

# %% [markdown]
# ## 5. Decay rate and the asymptotic constant

# %%
pts = [fams[n]["slope_point"] for n in order]
N.put(GR, "slope_range", [max(pts), min(pts)], at=["convergence} lie between $-", "lie between $-0.52$ and $-"])
anchors = {
    "Beta(1,1)": ["CI contains $-1/2$: $-", "$-1/2$: $-0.543$ [$-", "$-0.543$ [$-0.554, -"],
    "Beta(2,1)": ["-0.531$] for Beta(1,1), $-", "for Beta(1,1), $-0.523$ [$-", "$-0.523$ [$-0.537, -"],
    "Beta(1,2)": ["-0.511$] for Beta(2,1), $-", "for Beta(2,1), $-0.539$ [$-", "$-0.539$ [$-0.551, -"],
    "Beta(5,5)": ["-0.528$] for Beta(1,2), $-", "for Beta(1,2), $-0.581$ [$-", "$-0.581$ [$-0.594, -"],
    "Beta(0.5,0.5)": ["for Beta(5,5), and $-", "Beta(5,5), and $-0.540$ [$-", "and $-0.540$ [$-0.552, -"],
}
for n in order:
    f = fams[n]
    assert f["slope_ci_hi"] < -0.5  # no bootstrap interval contains -1/2
    a = anchors[n]
    N.put(GR, f"slope_{n}", f["slope_point"], at=a[0])
    N.put(GR, f"slope_interval_{n}", [f["slope_ci_lo"], f["slope_ci_hi"]], at=a[1:])
N.put(GR, "min_r2", floor_to(min(f["slope_r2"] for f in fams.values()), 3), at="Beta(0.5,0.5). $R^2 \\ge")
N.put(GR, "beta_half", [fams["Beta(0.5,0.5)"]["alpha"], fams["Beta(0.5,0.5)"]["beta"]],
      at=["] for Beta(", "] for Beta(0.5,", "U-shaped Beta(", "U-shaped Beta(0.5,", "only for Beta(",
          "only for Beta(0.5,"])
s2 = gro["sigma2_ushape_vs_bell"]
N.put(GR, "sigma2_u_shaped", s2["ushape_05_05"], at="family has $\\overline{\\sigma^2} \\approx")
N.put(GR, "sigma2_bell", s2["bell_5_5"], at="at $\\overline{\\sigma^2} \\approx")
N.put(GR, "sigma2_ratio", s2["ushape_05_05"] / s2["bell_5_5"], at="$\\overline{\\sigma^2}$ is about $")

# %% [markdown]
# ## 6. The size of the gap at T = 1000
#
# Under a family's law of $p$, the central-limit fluctuation of $T^{-1}\log\widehat E_T$ about the growth rate is
# $\sqrt{2/(\pi T)}\,\mathbb E\,\sigma(p)$, with $\sigma(p)^2=p(1-p)\log^2(p/(1-p))$ the variance of the one-step
# log-likelihood ratio against $\mathrm{Ber}(1/2)$; the expectation over the Beta law is computed by quadrature. The
# Monte-Carlo standard error of each measured gap is read from the width of its stored bootstrap interval. The
# exact expected regret of the add-one plug-in against the oracle bet is
# $\mathbb E[S\log p+(T-S)\log(1-p)]-\mathbb E[\log B(S+1,T-S+1)]$, with $S$ Beta-binomial under the family.

# %%
rel_gap = {n: fams[n]["T1000_relative_gap"] for n in order}
bound = 0.05  # the bound fixed before the run; the stored flags record which family meets it
assert [fams[n]["T1000_meets_005_bound"] for n in order] == [rel_gap[n] < bound for n in order]
N.put(GR, "relative_gap_bound", bound, at="at $T = 1000$ is below $")
N.put(GR, "relative_gap_u_shaped", rel_gap["Beta(0.5,0.5)"], at="for Beta(0.5, 0.5), at $")
others = [rel_gap[n] for n in order if n != "Beta(0.5,0.5)"]
N.put(GR, "relative_gap_others", [min(others), max(others)], at=["relative gaps between $", "gaps between $0.053$ and $"])
N.put(GR, "relative_gap_bell", rel_gap["Beta(5,5)"], at="is the largest at $")


def sigma(p: float) -> float:
    return math.sqrt(p * (1 - p)) * abs(math.log(p / (1 - p)))


def entropy(p: float) -> float:
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


ratio = {1000: [], 10000: []}
rse = []
predicted, measured, regrets = [], [], []
for n in order:
    f = fams[n]
    a, b = f["alpha"], f["beta"]
    e_sigma = integrate.quad(lambda p: sigma(p) * stats.beta.pdf(p, a, b), 0, 1, limit=200)[0]
    e_h = integrate.quad(lambda p: entropy(p) * stats.beta.pdf(p, a, b), 0, 1, limit=200)[0]
    rows = {r["T"]: r for r in f["rows"]}
    for t_len in ratio:
        r = rows[t_len]
        ratio[t_len].append(r["gap_per_trajectory_mean"] / (math.sqrt(2 / (math.pi * t_len)) * e_sigma))
        rse.append((r["gap_per_trajectory_ci_hi"] - r["gap_per_trajectory_ci_lo"]) / (2 * 1.959963984540054)
                   / r["gap_per_trajectory_mean"])
    t_len = 1000
    s = np.arange(t_len + 1)
    log_pmf = (special.gammaln(t_len + 1) - special.gammaln(s + 1) - special.gammaln(t_len - s + 1)
               + special.betaln(s + a, t_len - s + b) - special.betaln(a, b))
    expected_regret = -t_len * e_h - float(np.sum(np.exp(log_pmf) * special.betaln(s + 1, t_len - s + 1)))
    regrets.append(expected_regret)
    predicted.append(expected_regret / t_len / (math.log(2) - e_h))
    r = rows[1000]
    measured.append(abs(r["mean_growth_rate"] - r["mean_kl"]) / r["mean_kl"])
    print(f"{n:>14}: fluctuation ratio {ratio[1000][-1]:.3f} (T=1000) {ratio[10000][-1]:.3f} (T=1e4); "
          f"expected regret {expected_regret:.2f} nats; relative error measured {measured[-1]:.4f}, "
          f"predicted {predicted[-1]:.4f}")

N.put(GR, "fluctuation_ratio_1000", [min(ratio[1000]), max(ratio[1000])],
      at=["the per-trajectory gap is $", "gap is $1.00$ to $"])
N.put(GR, "fluctuation_ratio_10000", [min(ratio[10000]), max(ratio[10000])],
      at=["at $T = 1000$ and $", "$T = 1000$ and $0.92$ to $"])
N.put(GR, "monte_carlo_relative_se", [min(rse), max(rse)], at=["standard error of $", "error of $4\\%$ to $"])
N.put(GR, "plug_in_relative_error", [min(measured), max(measured)],
      at=["for each trajectory, is $", "trajectory, is $1.1\\%$ to $"])
N.put(GR, "plug_in_predicted_relative_error", [min(predicted), max(predicted)],
      at=["at $T = 1000$, predicts $", "predicts $1.1\\%$ to $"])

# %% [markdown]
# ## 7. Counts and settings the text prints as whole numbers
#
# The stream lengths, grid sizes and horizons of the two studies, read from the stored results. Where the text
# bounds a number ("within the first 150 steps"), the stored paths are checked against the bound. The terminal gaps
# agree to $d$ decimal places when they differ by less than $0.5\times10^{-d}$.

# %%
N.put(CK, "streams", len(ds), at=["comparison on ", "\\textbf{On all ", "curves on the ", "0.24]$ across the ",
                                  "the same constant on all "])
N.put(CK, "class_ordered_streams", len(class_ordered), at="so on those ")
for key, prefix, anchors in [("wine", "UCI-Wine-", ["Wine ($n = "]), ("iris", "UCI-Iris-", ["Iris ($n = "]),
                             ("balance_scale", "OpenML-BalanceScale", ["balance-scale ($n = "]),
                             ("pima", "OpenML-Pima", ["diabetes ($n = "]),
                             ("synthetic", "Synth-Ber-", ["0.6\\}$, $n = ", "of $p$ for $T = "])]:
    lengths = {d["T"] for n, d in ds.items() if n.startswith(prefix)}
    assert len(lengths) == 1
    N.put(CK, f"length_{key}", lengths.pop(), at=anchors)
N.put(CK, "classes_wine", sum(n.startswith("UCI-Wine-") for n in ds), at="Wine ($n = 178$, ")
N.put(CK, "classes_iris", sum(n.startswith("UCI-Iris-") for n in ds), at="Iris ($n = 150$, ")
N.put(CK, "grid_size", K, at=["k = 1, \\ldots, ", "throughout, where $K=", "best grid point with $K = ",
                             "which at $K = "])
N.put(CK, "grid_denominator", K + 1, at="\\{p_k = k / ")
N.put(CK, "grid_sizes_swept", sweep_k, at="reproduces that expression: $K \\in \\{")
bal = ds["OpenML-BalanceScale-LvsR"]["paths_orig"]
t_bal, dev_bal = half_count_deviation(bal)
opening = int(np.argmin(dev_bal == t_bal / 2))  # the examples before the first one of the other class
N.put(CK, "balance_scale_opening_run", opening, at=["which opens with $", "stream opens with $"])
spread = max(gaps) - min(gaps)
N.put(CK, "terminal_gap_agreement_decimals", math.floor(-math.log10(2 * spread)), at="streams to ")
settle = {}
for n in class_ordered:
    p = ds[n]["paths_orig"]
    g = np.asarray(p["kelly_regret_path"]) - np.asarray(p["cover_regret_path"])
    late = np.flatnonzero(np.abs(g - g[-1]) > 1e-4)
    settle[n] = int(np.asarray(p["T"])[late[-1] + 1]) if late.size else 1
settle_bound = 150
assert max(settle.values()) <= settle_bound
print("step after which the gap stays within 1e-4 of its terminal value:", settle)
N.put(CK, "gap_settles_within", settle_bound, at="within the first $")
N.put(AGG, "horizon_bound", max(d["T"] for d in ds.values()), at="study, at $T\\le ")
N.put(AGG, "grid_size", K, at="grid size $K=")

grc = diag["growth_rate"]["config"]
N.put(GR, "oracle_check_horizon", grc["T"], at="1.13\\%$ at $T = ")
N.put(GR, "oracle_check_trajectories", grc["B"], at="$T = 1000$, $B = ")
N.put(GR, "null_rate", gro["p0"], at="the simple null $p_0 = ")
N.put(GR, "trajectories", gro["B_traj"], at="each family runs $B = ")
N.put(GR, "horizons", gro["T_grid"], at="trajectories at each $T \\in \\{")
N.put(GR, "bell_parameters", [fams["Beta(5,5)"]["alpha"], fams["Beta(5,5)"]["beta"]],
      at=["] for Beta(", "for Beta(5,", "bell-shaped Beta(", "bell-shaped Beta(5, ", "$0.153$ (Beta(", "(Beta(5,"])
gap_horizon = 1000
assert gap_horizon in gro["T_grid"] and all(f"T{gap_horizon}_relative_gap" in f for f in fams.values())
N.put(GR, "gap_horizon", gap_horizon, at=["the gap at $T = ", "fluctuation at $T = ", "5.0\\%$ at $T = ",
                                          "3$ nats at $T = "])
N.put(GR, "largest_horizon", max(gro["T_grid"]), at="times it at $T = ")
N.put(GR, "plug_in_expected_regret", [min(regrets), max(regrets)], at="against the oracle, about $")

# %%
N.write(RES / "numbers_universal_portfolio.json")
print(json.dumps(N.groups, indent=1)[:1200])
