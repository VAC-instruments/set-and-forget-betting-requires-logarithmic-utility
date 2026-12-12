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
# # The checks that separate the logarithm from the power utilities
#
# This notebook draws the paper's figure of the horizon-stability gap, the heatmap of the value-of-information
# sweep and the triple-identification bars, writes the table of numerical checks, and records the numbers the
# paper prints about them.
#
# Its only input is `../results/rigidity_diagnostics.json`, written by `../reproduce/rigidity_diagnostics.py` in a
# few seconds on one CPU core. That script computes five checks. Four are computed at the power utilities
# $U_\gamma(x)=x^\gamma/\gamma$. At $U=\log$ these four are zero by the algebra of the logarithm, and they are
# entered as zero. The fifth is the growth rate of the log-optimal e-variable. The table's first row, the
# value-of-information identity, is not one of these checks. It is fixed text that summarizes the exact computation
# stored in `../results/side_information_exact_markets.json`, which `2_side_information.py` reads; this notebook
# does not read that file.
#
# The figures go to `../figures/`, the table to `../tables/numerical_checks.tex`, and the numbers to
# `../results/numbers_rigidity.json`, at full precision. A number carries the words printed just before it
# (`at`), so it is matched only where the paper prints it.
#
# Run it from this directory.

# %% [markdown]
# Before the first run, install the pinned packages from this folder: `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

import figure_style as fs
from reported import Reported

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter
    ROOT = Path.cwd().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

diag = json.loads((RES / "rigidity_diagnostics.json").read_text())
growth = diag["growth_rate"]
gap = diag["horizon_stability_gap"]
sweep = diag["value_of_information_sweep"]
triple = diag["triple_identification"]
trunc = diag["truncation_mismatch"]
N = Reported()
MAIN = "log_anytime"  # named after the paper's main source file, which is not in this repository

# Text sized for the width at which the paper prints each figure: the native width is the printed width.
RC = {
    "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5, "legend.fontsize": 9.5, "figure.dpi": 150, "savefig.dpi": 200,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
}
LOG_FLOOR = 1e-3  # where an exact zero is drawn on a logarithmic axis

# %% [markdown]
# ## 1. The horizon-stability gap (body figure)
#
# For each tuple $(u,v,\lambda)$, with $r=\lambda u+(1-\lambda)v$, the gap is
# $\Delta_\gamma=\psi_\gamma(r)-\lambda\psi_\gamma(u)-(1-\lambda)\psi_\gamma(v)$ with
# $\psi_\gamma(r)=r^{\gamma/(\gamma-1)}$. The curve is the mean of $|\Delta_\gamma|$ over the same 4096 tuples on a
# dense grid of exponents, drawn in two pieces around the singular point $\gamma=1$; the five points carry BCa 95%
# intervals, which lie within the markers. At $U=\log$, $\psi$ is constant and the gap is exactly zero.

# %%
cfg = gap["config"]
dense_g = np.array(gap["dense"]["gamma"])
dense_m = np.array(gap["dense"]["mean_abs_gap"])
assert np.all(dense_m > 0) and gap["log"]["mean_abs_gap"] == 0.0

with plt.rc_context(RC):
    fig, ax = plt.subplots(figsize=(4.2, 3.55), layout="constrained")
    (log_line,) = ax.plot([0.0, 2.05], [LOG_FLOOR, LOG_FLOOR], color=fs.LOG, ls="--", lw=1.8, zorder=2)
    ax.axvline(1.0, color=fs.OKABE["grey"], ls=":", lw=1.0, zorder=1)
    ax.annotate(r"$\gamma=1$", xy=(1.0, LOG_FLOOR * 1.4), xytext=(3, 0), textcoords="offset points",
                color=fs.OKABE["grey"], ha="left", va="bottom", fontsize=9.5)
    for sel in (dense_g < 1.0, dense_g > 1.0):
        (family_line,) = ax.plot(dense_g[sel], np.clip(dense_m[sel], LOG_FLOOR, None), color=fs.NEUTRAL,
                                 lw=2.0, zorder=3)
    handles = []
    for pt in gap["points"]:
        g, point = pt["gamma"], pt["mean_abs_gap"]
        lo = 0.0 if pt["ci_below"] is None else min(pt["ci_below"], point - LOG_FLOOR)
        hi = 0.0 if pt["ci_above"] is None else pt["ci_above"]
        col = fs.gamma_colour(g)
        ax.errorbar([g], [max(point, LOG_FLOOR)], yerr=[[lo], [hi]], fmt="o", ms=8, color=col, ecolor=col,
                    elinewidth=1.5, capsize=4, zorder=4)
        handles.append(Line2D([], [], marker="o", ms=6, ls="none", color=col))
    ax.set_yscale("log")
    ax.set_ylim(LOG_FLOOR * 0.7, max(dense_m) * 3)
    ax.set_xlim(0.0, 2.05)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
    ax.set_xlabel(r"CRRA exponent $\gamma$", fontsize=9.5)
    ax.set_ylabel(f"mean $|\\Delta_\\gamma(u,v,\\lambda)|$\nover {cfg['n_tuples']} tuples", fontsize=9.5)
    ax.tick_params(labelsize=9.5)
    sampled = ",".join(f"{g:g}" if g != 2.0 else "2.0" for g in cfg["gammas"])
    ax.legend(
        [log_line, family_line, tuple(handles)],
        [r"$U=\log:\ \Delta \equiv 0$ (drawn near the bottom)",
         r"$U_\gamma(x)=x^\gamma/\gamma:\ \mathrm{mean}\ |\Delta_\gamma|$",
         rf"sampled $\gamma\in\{{{sampled}\}}$"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)},
        loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=False, fontsize=9.5, handlelength=2.6,
    )
    # Constrained layout re-flows around a legend hung below a panel; run it to its fixed point.
    for _ in range(8):
        fig.draw_without_rendering()
    fig.savefig(FIG / "horizon_stability_gap.pdf", metadata=fs.PDF_METADATA)
    plt.close(fig)

for pt in gap["points"]:
    print(f"gamma = {pt['gamma']:>4}: mean |Delta| = {pt['mean_abs_gap']:.4f}")

# Numbers the paper prints about this figure and its construction: in the main text and the figure's caption, and
# the convex members named in the caption of the table of numerical checks.
convex = [g for g in cfg["gammas"] if g > 1]
N.put(MAIN, "convex_members_numerical_section", convex, at="convex members $\\gamma\\in\\{")
N.put(MAIN, "tuple_u_low", cfg["u_range"][0], at="drawn uniformly from $[")
N.put(MAIN, "tuple_lambda_low", cfg["lambda_range"][0], at="from $[0.5,2]^2\\times[")
N.put(MAIN, "tuple_lambda_high", cfg["lambda_range"][1], at="from $[0.5,2]^2\\times[0.1,")
N.put(MAIN, "convex_members_table_caption", convex, at="the entries at $\\gamma\\in\\{")

# %% [markdown]
# ## 2. The value-of-information sweep (heatmap)
#
# A label $G$, uniform on $\{0,1\}$, picks the law of $T$ bits: $\mathrm{Ber}(1/2)$ or $\mathrm{Ber}(p_{\rm alt})$,
# with $p_{\rm alt}$ set so that the exact mutual information $I(\mathcal F_T;G)$ equals each target level. The
# cell value is the log-wealth slope $s_\gamma=\gamma c_\gamma$ at unit wealth of the value of side information;
# it is zero at $U=\log$, where the value equals $I(\mathcal F_T;G)$ at every wealth.

# %%
scfg = sweep["config"]
gammas_f1 = scfg["gammas"]
depths = scfg["tree_depths"]
infos = scfg["info_levels_nats"]
rows = sweep["rows"]
assert all(r["log_wealth_slope"] == 0.0 for r in rows if r["utility"] == "log")
assert all(r["log_wealth_slope"] > 0 for r in rows if r["utility"] == "power")
# The exact mutual information hits each target level.
assert max(abs(r["mi_nats"] - r["info_level_nats"]) for r in rows) < 1e-12


def slope_matrix(gamma: float | None) -> np.ndarray:
    m = np.full((len(depths), len(infos)), np.nan)
    for r in rows:
        if (gamma is None and r["utility"] == "log") or (r["utility"] == "power" and r["gamma"] == gamma):
            m[depths.index(r["T"]), infos.index(r["info_level_nats"])] = abs(r["log_wealth_slope"])
    return m


g_mats = {g: slope_matrix(g) for g in gammas_f1}
all_pos = np.concatenate([m[np.isfinite(m) & (m > 0)] for m in g_mats.values()])
vmin, vmax = all_pos.min(), all_pos.max()
# Within each depth, the slope grows with the mutual information and with gamma, in every configuration.
for m in g_mats.values():
    assert np.all(np.diff(m, axis=1) > 0)
assert all(np.all(g_mats[b] > g_mats[a]) for a, b in zip(gammas_f1, gammas_f1[1:]))

with plt.rc_context(RC):
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.3), sharey=True, layout="constrained")
    panels = [(0, 0, None), (0, 1, gammas_f1[0]), (1, 0, gammas_f1[1]), (1, 1, gammas_f1[2])]
    im = None
    for rr, cc, g in panels:
        ax = axes[rr, cc]
        if g is None:
            ax.imshow(np.zeros((len(depths), len(infos))), cmap="Greys", vmin=0, vmax=1, aspect="auto",
                      origin="lower")
            for i in range(len(depths)):
                for j in range(len(infos)):
                    ax.text(j, i, "0", ha="center", va="center", fontsize=9, color="#333333")
            ax.set_title(r"$U=\log$  ($s_{\log}=0$)", fontsize=10)
        else:
            m = g_mats[g]
            im = ax.imshow(m, cmap="viridis", norm=LogNorm(vmin=vmin, vmax=vmax), aspect="auto", origin="lower")
            for i in range(len(depths)):
                for j in range(len(infos)):
                    val = m[i, j]
                    frac = (math.log10(max(val, vmin)) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin))
                    if val < 1e-3:  # the fixed-point form ("0.00033") fills the cell edge to edge
                        mant, ex = f"{val:.1e}".split("e")
                        label = f"{mant}e{int(ex)}"
                    else:
                        label = f"{val:.2g}"
                    ax.text(j, i, label, ha="center", va="center", fontsize=8.5,
                            color="white" if frac < 0.55 else "black")
            ax.set_title(rf"$U_\gamma,\ \gamma={g:g}$", fontsize=10)
        ax.set_xticks(range(len(infos)))
        ax.set_xticklabels([f"{x:g}" for x in infos], rotation=45, ha="right", fontsize=9.5)
        if rr == 0:
            ax.tick_params(labelbottom=False)
        ax.set_yticks(range(len(depths)))
        ax.set_yticklabels([str(t) for t in depths], fontsize=9.5)
        if cc == 0:
            ax.set_ylabel("tree depth $T$", fontsize=9.5)
        if rr == 1:
            ax.set_xlabel(r"mutual information $I(\mathcal{F}_T;G)$ (nats)", fontsize=9.5)
        ax.grid(False)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.05, aspect=45, pad=0.02)
    cbar.set_label(r"$s_\gamma=\gamma c_\gamma$ (log scale)", fontsize=9.5)
    cbar.ax.tick_params(labelsize=9.5)
    fig.savefig(FIG / "value_of_information_slope.pdf", metadata=fs.PDF_METADATA)
    plt.close(fig)

slope_means = {g: float(np.mean([r["log_wealth_slope"] for r in rows if r["gamma"] == g])) for g in gammas_f1}
print("mean slope by gamma:", {g: f"{v:.3e}" for g, v in slope_means.items()})

N.put(MAIN, "sweep_null_rate", 0.5, at="the null $\\mathrm{Ber}(")
N.put(MAIN, "sweep_mi_levels", infos, at="the target $\\mathrm{MI}\\in\\{")
N.put(MAIN, "sweep_gammas", gammas_f1, at="$U_\\gamma$ at $\\gamma\\in\\{")
N.put(MAIN, "sweep_mi_levels_caption", [infos[0], infos[-1]], at="$\\mathrm{MI}\\in\\{")
N.put(MAIN, "sweep_gammas_caption", gammas_f1, at="$U_\\gamma$ ($\\gamma\\in\\{")

# %% [markdown]
# ## 3. Triple identification on Bernoulli streams (bars)
#
# For each power utility, $E_\gamma\propto E_\star^{1/(1-\gamma)}$ normalized under the null, and the three role
# gaps: $\Delta_a$ (the growth gap to $E_\star$), $\Delta_b$ (the numéraire excess) and $\Delta_c$ (the
# log-dominance gap), each averaged over the alternatives $p\ne 1/2$. $\Delta_c=\Delta_a$ by linearity of
# expectation, so it is not drawn.

# %%
tcfg = triple["config"]
means = triple["means_over_alternatives"]
tri_gammas = tcfg["gammas"]
for g in tri_gammas:
    a, c = means["delta_a"][f"{g:g}"], means["delta_c"][f"{g:g}"]
    assert abs(a - c) <= 1e-9 * max(abs(a), 1.0), (g, a, c)
    assert a > 0 and means["delta_b"][f"{g:g}"] > 0
# At p = 1/2 the null and the alternative coincide and every gap is zero.
assert all(abs(r["delta_a"]) < 1e-12 and r["delta_b"] < 1e-12 for r in triple["rows"] if r["p_alt"] == 0.5)

with plt.rc_context(RC):
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 3.3), layout="constrained")
    for ax, (key, label) in zip(axes, [("delta_a", r"(a) $\Delta_a$: GRO gap (nats)"),
                                       ("delta_b", r"(b) $\Delta_b$: numéraire excess")], strict=True):
        x = np.arange(len(tri_gammas))
        pts = [max(means[key][f"{g:g}"], LOG_FLOOR) for g in tri_gammas]
        ax.bar(x, pts, color=[fs.gamma_colour(g) for g in tri_gammas], width=0.6, zorder=3)
        for xi, p in zip(x, pts, strict=True):
            e = math.floor(math.log10(p))
            ax.text(xi, p * 1.2, (rf"${p / 10 ** e:.1f}\times10^{{{e}}}$" if p >= 1e4 else f"{p:.2g}"),
                    ha="center", va="bottom", fontsize=9, color="#222222")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([rf"$\gamma={g:g}$" for g in tri_gammas], fontsize=9.5)
        ax.set_title(label, fontsize=10)
        ax.set_ylim(LOG_FLOOR * 0.6, max(pts) * 8)
        if key == "delta_a":
            ax.set_ylabel("violation magnitude (log scale)")
    fig.supxlabel(r"$U=\log$: both gaps are exactly 0 (below the logarithmic axis)", fontsize=9.5, color=fs.LOG)
    fig.savefig(FIG / "triple_identification_bernoulli.pdf", metadata=fs.PDF_METADATA)
    plt.close(fig)

alts = [p for p in tcfg["p_alts"] if p != tcfg["p_null"]]
N.put(MAIN, "triple_alternatives", tcfg["p_alts"], at="$\\mathrm{Ber}(p)$, $p\\in\\{")
N.put(MAIN, "triple_gammas", tri_gammas, at="power utility $U_\\gamma$ with $\\gamma\\in\\{")
N.put(MAIN, "triple_convex_gamma", tri_gammas[-1], at=["at the convex $\\gamma=", "largest at $\\gamma=",
                                                      "violation at $\\gamma="])
N.put(MAIN, "triple_alternatives_caption", alts, at="averaged over the alternatives $p\\in\\{")

# %% [markdown]
# ## 4. The truncation mismatch
#
# The $L^1$ distance between the replication value of the horizon-$T$ optimum of $U_{0.5}$ and the horizon-$t$
# optimum, in closed form on three markets. It is zero for $U=\log$ everywhere and zero for $U_{0.5}$ on the two
# markets with independent increments, up to floating-point round-off.

# %%
tr = trunc["config"]
for regime in ("binomial", "continuous"):
    assert max(trunc[regime]["power"]) < 1e-12, (regime, trunc[regime]["power"])
mix_max = max(trunc["mixture"]["power"])
assert min(trunc["mixture"]["power"]) > 0
print(f"mixture regime: max over t of the mismatch {mix_max:.4f}")
N.put(MAIN, "truncation_power_exponent", tr["gamma"], at=["against $U_{", "computed for $U_{", "under $U_{"])
N.put(MAIN, "truncation_sigma", tr["sigma"], at="with $\\sigma=")
N.put(MAIN, "truncation_mixture_max", mix_max, at="with maximum $")

# %% [markdown]
# ## 5. The table of numerical checks
#
# The notebook writes the table's `tabular`; the caption and the label stay in the paper. Printed values carry the
# precision the paper prints them at.

# %%
gr = {r["p"]: r for r in growth["rows"]}
gcfg = growth["config"]
assert gr[0.5]["empirical_rate"] == 0.0 and gr[0.5]["predicted_kl_nats"] == 0.0


def sci(x: float, digits: int) -> str:
    """``x`` as m{\\cdot}10^{e} with ``digits`` decimals in the mantissa."""
    e = math.floor(math.log10(abs(x)))
    m = x / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    exp = f"{{{e}}}" if (e < 0 or e > 9) else f"{e}"
    return f"{m:.{digits}f}{{\\cdot}}10^{exp}"


def fmt_set(xs) -> str:
    return ",".join(xs)


gap_means = [pt["mean_abs_gap"] for pt in gap["points"]]
s_means = [slope_means[g] for g in gammas_f1]
da = [means["delta_a"][f"{g:g}"] for g in tri_gammas]
db = [means["delta_b"][f"{g:g}"] for g in tri_gammas]
p_low, p_mid, p_high = gcfg["p_alts"]
rel_low, rel_high = gr[p_low]["relative_error"], gr[p_high]["relative_error"]
gamma_set = ",".join("2.0" if g == 2.0 else f"{g:g}" for g in cfg["gammas"])

lines = [
    r"\begin{tabular}{l >{\raggedright\arraybackslash}p{0.30\textwidth} >{\raggedright\arraybackslash}p{0.39\textwidth}}",
    r"\toprule",
    r"\textbf{Check} & \textbf{What it measures} & \textbf{Outcome} \\",
    r"\midrule",
    (r"Value-of-information identity & Value of side information under $\log$ at eight initial wealths from $x=1$ "
     r"to $x=10^4$ on exactly solvable markets. & $\log$: equals $I(\F_T;G)$ at every wealth, up to the cancellation "
     r"error of subtracting two value functions. \\"),
    (rf"Growth rate & GRO growth rate on i.i.d.\ Bernoulli$(p)$, $p\in\{{{p_low:g},{p_mid:g},{p_high:g}\}}$ "
     rf"vs.\ $p_0={gcfg['p_null']:g}$, $T=10^{round(math.log10(gcfg['T']))}$, $B={gcfg['B']}$. & $\log$: "
     rf"$T^{{-1}}\E[\log E^*_T]$ matches $D_{{\mathrm{{KL}}}}(\mathrm{{Ber}}(p)\|\mathrm{{Ber}}({gcfg['p_null']:g}))$ "
     rf"to relative error ${100 * rel_low:.2f}\%$ at $p={p_low:g}$ and ${100 * rel_high:.2f}\%$ at $p={p_high:g}$; "
     rf"at $p={p_mid:g}$ both the target and the estimate are exactly zero. \\"),
    (rf"Horizon-stability gap & Mean of $|\Delta_U|$, with $\Delta_U$ the horizon-stability gap, over "
     rf"${cfg['n_tuples']}$ tuples $(u,v,\lambda)\in[{cfg['u_range'][0]:g},{cfg['u_range'][1]:g}]^2\times"
     rf"[{cfg['lambda_range'][0]:g},{cfg['lambda_range'][1]:g}]$. & $\log$: $\Delta_U\equiv 0$. $U_\gamma$ at "
     rf"$\gamma\in\{{{gamma_set}\}}$: mean $|\Delta_U|\in\{{{fmt_set(f'{x:.3f}' for x in gap_means)}\}}$. \\"),
    (rf"Value-of-information sweep & Log-wealth slope $s_\gamma$ at unit wealth of the value of side information "
     rf"across $T\in\{{{','.join(str(t) for t in depths)}\}}$ and mutual information "
     rf"$I(\F_T;G)\in\{{{infos[0]:g},\dots,{infos[-1]:g}\}}$ nats (exact, no sampling). & $\log$: $s_{{\log}}=0$ "
     rf"exactly across all {len(depths) * len(infos)} configurations. $U_\gamma$ at "
     rf"$\gamma\in\{{{','.join(f'{g:g}' for g in gammas_f1)}\}}$: mean "
     rf"$s_\gamma\in\{{{fmt_set(sci(x, 2) for x in s_means)}\}}$, increasing toward the $\gamma=1$ singularity. \\"),
    (rf"Triple-identification gaps & Triple-identification gaps $(\Delta_a,\Delta_b,\Delta_c)$ on $T={tcfg['T']}$, "
     rf"$B={tcfg['B']}$, streams drawn from $\mathrm{{Ber}}(p)$, "
     rf"$p\in\{{{','.join(f'{p:g}' for p in tcfg['p_alts'])}\}}$, against the null "
     rf"$\mathrm{{Ber}}(1/2)$. & $\log$: $\Delta_a=\Delta_b=\Delta_c=0$. $U_\gamma$ at "
     rf"$\gamma\in\{{{','.join(f'{g:g}' for g in tri_gammas)}\}}$ ($p\ne 1/2$): $\Delta_a$ averages "
     rf"$\{{{da[0]:.3f},{da[1]:.2f},{da[2]:.2f}\}}$ nats; "
     rf"$\Delta_b\in\{{{sci(db[0], 1)},{db[1]:.1f},{sci(db[2], 2)}\}}$. \\"),
    (rf"Truncation mismatch & Truncation mismatch $\|W_t-X^*_t\|_{{L^1}}$ at $T={tr['T']}$, $x={tr['x']:g}$, three "
     rf"regimes (binomial / continuous / mixture). & $\log$: $\mathrm{{Mismatch}}_t=0$ identically across all $t$, "
     rf"all regimes. $U_{{{tr['gamma']:g}}}$: $0$ in exact arithmetic in the binomial and continuous "
     rf"regimes, whose increments "
     rf"are independent; max-over-$t$ ${mix_max:.2f}$ in the mixture regime. \\"),
    r"\bottomrule",
    r"\end{tabular}",
]
(TAB / "numerical_checks.tex").write_text("\n".join(lines) + "\n")
print((TAB / "numerical_checks.tex").read_text())

# %% [markdown]
# ## 6. The exponents the paper names for these checks
#
# The paper states which members of the power family each check covers. They are read here from the stored
# configuration, so the printed sets are the sets the checks ran with.

# %%
tri_config = triple["config"]
assert tri_config["T"] == 50
convex_members = [g for g in gap["config"]["gammas"] if g > 1]
N.put(MAIN, "triple_identification_exponents", tri_config["gammas"],
      at="check runs at $T=50$ for $\\gamma\\in\\{")
N.put(MAIN, "value_of_information_exponents", sweep["config"]["gammas"], at="sweep covers $\\gamma\\in\\{")
N.put(MAIN, "horizon_stability_convex_exponents", convex_members,
      at="adds the convex members $\\gamma\\in\\{")

# %% [markdown]
# ## 7. Counts and settings the text prints as whole numbers
#
# The sizes and settings of the checks, read from the stored configurations.

# %%
seeds = {diag[k]["config"]["seed"] for k in ("growth_rate", "horizon_stability_gap", "triple_identification")}
assert len(seeds) == 1
voi_cfg = sweep["config"]
log_rows = [r for r in sweep["rows"] if r["utility"] == "log"]
assert len(log_rows) == len(voi_cfg["tree_depths"]) * len(voi_cfg["info_levels_nats"])
tm_cfg = diag["truncation_mismatch"]["config"]
N.put(MAIN, "stability_tuples", gap["config"]["n_tuples"], at="at $u=u_\\gamma$, over $")
N.put(MAIN, "seed", seeds.pop(), at="of the accompanying code (seed $")
N.put(MAIN, "tree_depths", voi_cfg["tree_depths"], at=["tree depths $T\\in\\{", "across tree depth $T\\in\\{"])
N.put(MAIN, "value_of_information_configurations", len(log_rows), at="exactly zero across all ")
N.put(MAIN, "triple_trajectories", tri_config["B"], at="we draw $B=")
N.put(MAIN, "triple_horizon", tri_config["T"], at=["data of length $T=", "is not drawn. $T="])
N.put(MAIN, "triple_null_rate", tri_config["p_null"], at="The null is $\\mathrm{Ber}(")
N.put(MAIN, "truncation_horizon", tm_cfg["T"], at="on three regimes, $T=")
N.put(MAIN, "truncation_binomial_steps", tm_cfg["binomial_steps"], at="increments in $\\{")
N.put(MAIN, "truncation_binomial_probabilities", tm_cfg["binomial_probs"], at="with probabilities $\\{")
N.put(MAIN, "truncation_mixture_weight", tm_cfg["mixture_weight"], at="\\emph{mixture}: ")

# %%
N.write(RES / "numbers_rigidity.json")
print(json.dumps(N.groups, indent=1)[:2000])
