"""Figures of the real-stream studies: drawn from the saved results only."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window; a desktop backend can shift text and axes
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, LogLocator

import figure_style as fs


def draw_triple_identification_ab(results: dict, path: Path) -> None:
    """(a) role gaps by utility; (b) |Delta_a| along the stream; (c) the cumulative log e-process.

    Printed at 6.3 in, the native width, saved without a tight bounding box.
    """
    pu = results["per_utility"]
    gammas = results["config"]["gammas"]
    alpha = results["config"]["alpha"]
    colour = {g: fs.gamma_colour(g) for g in gammas}
    rc = {"font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9.5,
          "ytick.labelsize": 9.5, "legend.fontsize": 9.5}
    with plt.rc_context(rc):
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.3, 3.3))
        metrics = (("delta_a", r"$\Delta_a$"), ("delta_b", r"$\Delta_b$"), ("delta_c", r"$\Delta_c$"))
        width = 0.26
        for j, g in enumerate(gammas):
            key = f"gamma_{g:g}"
            for i, (nm, _) in enumerate(metrics):
                cells = np.asarray(pu[key][f"{nm}_cells"], dtype=float)
                xc = i + (j - 1) * width
                ax1.bar(xc, cells.mean(), width, color=colour[g], zorder=2, label=f"{g:g}" if i == 0 else None)
                ax1.plot(np.full(cells.size, xc), cells, "o", ms=2.2, color="#222222", zorder=3)
        ax1.set_yscale("log")
        ax1.set_xticks(range(len(metrics)))
        ax1.set_xticklabels([lab for _, lab in metrics])
        ax1.set_ylabel("role gap (log scale)")
        ax1.set_ylim(8e-5, 3.0)
        ax1.set_title("(a) role gaps")
        ax1.legend(frameon=False, loc="upper left", title=r"$\gamma$", handlelength=0.9, handletextpad=0.4,
                   borderaxespad=0.3)
        traj = results["trajectory"]
        hs = np.asarray(traj["horizons"])
        for g in gammas:
            da = np.abs(np.asarray(traj["per_util"][f"gamma_{g:g}"]["delta_a"], dtype=float))
            ax2.plot(hs, da, marker="o", ms=2.2, lw=1.2, color=colour[g], label=f"$\\gamma={g:g}$")
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlabel("horizon $t$")
        ax2.set_ylabel(r"$|\Delta_a|$ (nats per step)")
        ax2.set_title(r"(b) $|\Delta_a|$ along the stream")
        ax2.grid(True, alpha=0.25, which="major")
        thresh = math.log(1.0 / alpha)
        ax3.plot(hs, np.asarray(traj["per_util"]["log"]["cum_logE_star"], dtype=float), lw=2.0, color=fs.LOG,
                 label=r"$U=\log$", zorder=3)
        for g in gammas:
            ax3.plot(hs, np.asarray(traj["per_util"][f"gamma_{g:g}"]["cum_logE_U"], dtype=float), lw=1.2,
                     color=colour[g])
        ax3.axhline(thresh, color="#222222", ls="--", lw=0.9)
        ax3.text(1.3, thresh * 1.5, r"$\log(1/\alpha)$", fontsize=9.5, va="bottom")
        ax3.set_xscale("log")
        ax3.set_yscale("symlog", linthresh=10.0)
        ax3.set_xlabel("horizon $t$")
        ax3.set_ylabel(r"$\log E_t$")
        ax3.set_title("(c) evidence")
        ax3.legend(frameon=False, loc="upper left", handlelength=1.0)
        fig.text(0.5, 0.005, r"$U=\log$: all three role gaps are exactly 0, below the log axes of (a) and (b)",
                 ha="center", va="bottom", fontsize=9.5, color=fs.LOG)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)


def draw_hedge_stability(results: dict, path: Path) -> None:
    """(a) the learning-rate horizon-stability gap against eta; (b) regret against the best expert."""
    pe = results["per_eta"]
    etas = results["config"]["etas"]
    rc = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9.5,
          "ytick.labelsize": 9.5, "legend.fontsize": 9}
    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.3), layout="constrained")
        xs = [float(e) for e in etas]
        means = [pe[f"{e:g}"]["mean_stability_gap"] for e in etas]
        los = [pe[f"{e:g}"]["mean_stability_gap"] - pe[f"{e:g}"]["ci_lo"] for e in etas]
        his = [pe[f"{e:g}"]["ci_hi"] - pe[f"{e:g}"]["mean_stability_gap"] for e in etas]
        yerr = np.abs(np.vstack([los, his]))
        # The reference line is drawn under the data, so the interval at eta = 1 stays visible.
        ax1.errorbar(xs, means, yerr=yerr, marker="o", color=fs.OKABE["blue"], capsize=3, lw=1.4, zorder=3)
        ax1.axvline(1.0, color=fs.LOG, ls="--", lw=1.2, zorder=1, label=r"$\eta=1$ (Bayes/Kelly)")
        ax1.set_xscale("log")
        ax1.set_xlabel(r"learning rate $\eta$")
        ax1.set_ylabel("mean gap $g_\\eta$")
        ax1.set_title("(a) horizon-stability gap")
        ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        ax1.grid(True, alpha=0.25, which="both")
        regrets = [pe[f"{e:g}"]["mean_regret_vs_best_expert"] for e in etas]
        ax2.plot(xs, regrets, marker="s", color=fs.OKABE["green"], lw=1.4, zorder=3)
        ax2.axvline(1.0, color=fs.LOG, ls="--", lw=1.2, zorder=1)
        ax2.set_xscale("log")
        ax2.set_xlabel(r"learning rate $\eta$")
        ax2.set_ylabel("mean regret vs best fixed expert\n(nats)")
        ax2.set_title("(b) regret against the best expert")
        ax2.grid(True, alpha=0.25, which="both")
        for _ in range(8):
            fig.draw_without_rendering()
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)


def draw_hedge_optimality(results: dict, path: Path) -> list:
    """(a) mean regret by horizon and learning rate; (b) the share of readings above log K.

    Returns the minimizing rate at each horizon, as drawn on the top axis.
    """
    res = results["real"]
    horizons = np.asarray(res["horizons"], dtype=float)
    etas = sorted(res["mean_regret"], key=float)
    log_k = float(res["log_K"])
    others = [e for e in etas if float(e) != 1.0]
    # A sequential scale for the learning rates other than the Bayes point, which is black.
    shade = {e: plt.cm.cividis(0.08 + 0.84 * i / max(len(others) - 1, 1)) for i, e in enumerate(others)}
    rc = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9.5,
          "ytick.labelsize": 9.5, "legend.fontsize": 9}
    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.6), layout="constrained", width_ratios=[1.35, 1.0])
        table = np.array([res["mean_regret"][e] for e in etas])
        for e in etas:
            y = np.asarray(res["mean_regret"][e], dtype=float)
            if float(e) == 1.0:
                ax1.plot(horizons, y, color=fs.LOG, lw=2.2, marker="o", ms=3.5, zorder=4, label=r"$\eta=1$ (Bayes)")
            else:
                ax1.plot(horizons, y, color=shade[e], lw=1.3, marker="o", ms=2.6, zorder=3, label=rf"$\eta={float(e):g}$")
        best = table.argmin(axis=0)
        right = ax1.secondary_yaxis("right")
        right.set_yticks([log_k])
        right.set_yticklabels([r"$\log K$"])
        ax1.set_xscale("log")
        ax1.set_xticks(horizons)
        ax1.set_xticklabels([f"{int(h)}" for h in horizons])
        ax1.minorticks_off()
        top = ax1.secondary_xaxis("top")
        top.set_xticks(horizons)
        top.set_xticklabels([f"{float(etas[i]):g}" for i in best])
        top.minorticks_off()
        top.set_xlabel(r"regret-minimizing $\eta$")
        ax1.set_xlabel("horizon $T$")
        ax1.set_ylabel("mean regret against the\nbest fixed expert (nats)")
        ax1.set_title("(a) mean regret by horizon")
        ax1.grid(True, alpha=0.25)
        frac = [100.0 * float(res["fraction_of_cells_above_logK"][e]) for e in etas]
        ys = np.arange(len(etas))[::-1]
        ax2.barh(ys, frac, height=0.7, zorder=3, color=[fs.LOG if float(e) == 1.0 else shade[e] for e in etas])
        for y, f in zip(ys, frac, strict=True):
            ax2.text(f + 1.5, y, f"{f:.0f}", ha="left", va="center", fontsize=9)
        ax2.set_yticks(ys)
        ax2.set_yticklabels([f"{float(e):g}" for e in etas])
        ax2.set_ylabel(r"learning rate $\eta$")
        ax2.set_xlabel(r"readings above $\log K$ (%)")
        ax2.set_xlim(0, max(frac) * 1.2)
        ax2.set_title(r"(b) share above $\log K$")
        ax2.grid(True, axis="x", alpha=0.25)
        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, columnspacing=1.0,
                   handlelength=1.6)
        for _ in range(8):
            fig.draw_without_rendering()
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)
    return [float(etas[i]) for i in best]


def draw_clinical_replay(results: dict, true_gamma: dict, path: Path) -> None:
    """Anytime power per treatment arm. ``true_gamma`` maps each stored CRRA key to the member it measures."""
    traj = results["trajectory"]
    tests = ["kelly", "wald"] + list(true_gamma)
    colors = {"kelly": fs.LOG, "wald": fs.WALD_MISSPEC, "vw": fs.MIXTURE}
    for key, g in true_gamma.items():
        colors[key] = fs.gamma_colour(g)

    def label(key: str) -> str:
        if key in true_gamma:
            return f"CRRA $\\gamma$={true_gamma[key]:g}"
        return {"kelly": "Kelly (plug-in) = uniform mixture", "wald": "Wald SPRT (mis-specified)",
                "vw": "uniform mixture"}.get(key, key)

    treat_arms = [a for a, d in traj.items() if d["regime"] == "treatment"]
    n = len(treat_arms)
    rc = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9.5,
          "ytick.labelsize": 9.5, "legend.fontsize": 9}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, max(n, 1), figsize=(6.3, 3.0), squeeze=False, layout="constrained")
        for j, arm in enumerate(treat_arms):
            ax = axes[0][j]
            for k in tests:
                pp = np.array(traj[arm]["tests"][k])
                ts = np.arange(1, pp.size + 1)
                ax.plot(ts, pp, color=colors.get(k, "#888"), lw=2.0 if k == "kelly" else 1.4,
                        ls="--" if k == "wald" else "-", zorder=3 if k == "kelly" else 2, label=label(k))
            ax.set_xscale("log")
            ax.set_xlabel("horizon $t$ (patients)")
            if j == 0:
                ax.set_ylabel(r"anytime power $P[\mathrm{rejected\ by\ }t]$")
                ax.legend(frameon=False, loc="upper left")
            ax.set_title({"Lev": "levamisole arm", "Lev+5FU": "levamisole + 5-FU arm"}.get(arm, f"arm {arm}"))
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, alpha=0.25)
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)


def draw_crra_sweep(res: dict, path: Path) -> None:
    """(a) the tilt formulation on the clinical replay; (b) the betting-fraction formulation, paired difference."""
    logp = res["reference_log"]["power"]

    def series(d):
        gs = np.array([v["gamma"] for v in d.values()])
        ps = np.array([v["power"] for v in d.values()])
        lo = np.array([v["power_ci95"][0] for v in d.values()])
        hi = np.array([v["power_ci95"][1] for v in d.values()])
        o = np.argsort(gs)
        return gs[o], ps[o], lo[o], hi[o]

    def sides(g):
        # The band 0.85 < gamma < 1.15 is not measured: each side is drawn on its own.
        return (g <= 0.85 + 1e-9, g >= 1.15 - 1e-9)

    rc = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9.5,
          "ytick.labelsize": 9.5, "legend.fontsize": 9}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.9), layout="constrained")
        ax = axes[0]
        g, p, lo, hi = series(res["armA_tilt"])
        for k, sel in enumerate(sides(g)):
            ax.plot(g[sel], p[sel], "-", color=fs.SERIES_A, lw=1.9, marker="o", ms=3.4,
                    label=r"exponent $1/(1-\gamma)$" if k == 0 else None)
            ax.fill_between(g[sel], lo[sel], hi[sel], color=fs.SERIES_A, alpha=0.16, lw=0)
        ax.axhline(logp, color=fs.LOG, lw=1.6, ls=":", label=rf"plug-in $\log$ reference ({logp:.3f})")
        ax.set_xlim(-2.2, 2.2)
        ax.axvspan(-2.2, 1.0, color="0.85", alpha=0.45, zorder=0)
        ax.text(-0.6, 1.13, "in-hypothesis $\\gamma<1$", ha="center", va="center", fontsize=9, color="0.3")
        ax.set_xlabel(r"CRRA parameter $\gamma$")
        ax.set_ylabel(r"anytime power at $T$")
        ax.set_title("(a) tilt formulation: plug-in step factors\nraised to $1/(1-\\gamma)$, clinical replay")
        ax.set_ylim(-0.03, 1.22)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        ax = axes[1]
        g, p, lo, hi = series(res["armB_fraction"])
        for k, sel in enumerate(sides(g)):
            ax.plot(g[sel], p[sel], "-", color=fs.SERIES_B, lw=1.9, marker="s", ms=3.4,
                    label=r"CRRA-optimal bet (no exponent used)" if k == 0 else None)
            ax.fill_between(g[sel], lo[sel], hi[sel], color=fs.SERIES_B, alpha=0.16, lw=0)
        ax.axhline(res["reference_log"]["armB_power"], color=fs.LOG, lw=1.6, ls=":", label="oracle $\\log$ reference")
        ax.set_xlim(-2.2, 2.2)
        ax.axvspan(-2.2, 1.0, color="0.85", alpha=0.45, zorder=0)
        ax.set_xlabel(r"CRRA parameter $\gamma$")
        ax.set_title("(b) betting-fraction formulation,\npaired difference")
        ax.set_ylim(-0.03, 1.22)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        for _ in range(8):
            fig.draw_without_rendering()
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)


def collapsed_streams(res: dict) -> set[str]:
    """Streams whose within-state binning collapsed: kernel drift above 1e-3 before renormalization."""
    streams = res.get("provenance", {}).get("streams", {})
    return {n for n, v in streams.items() if v.get("kernel_drift_before_renorm", 0.0) > 1e-3}


def draw_truncation(res: dict, path: Path) -> None:  # noqa: PLR0915
    """Top: the relative truncation defect against t'; bottom: its maximum over t', over the 95th percentile of that
    maximum on the stream's own time shuffles."""
    cells = res["per_cell"]
    streams = list(dict.fromkeys(c["measurements"]["stream"] for c in cells))
    nonlog = [v for c in cells if c["measurements"]["gamma"] != 0.0 and not c["measurements"].get("at_float64_roundoff")
              for v in c["measurements"]["rel_defect_by_t"].values() if v > 0]
    # The log defect is zero in exact arithmetic; its line runs one decade under the smallest non-log reading.
    top_floor = 10.0 ** (math.floor(math.log10(min(nonlog))) - 1)
    rc = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9.5, "xtick.labelsize": 9.5,
          "ytick.labelsize": 9.5, "legend.fontsize": 9}
    collapsed = collapsed_streams(res)
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, len(streams), figsize=(6.3, 5.6), squeeze=False, sharey="row", layout="constrained")
        mid = len(streams) // 2
        roundoff_panels: set[int] = set()
        for j, sname in enumerate(streams):
            ax = axes[0][j]
            for c in cells:
                m = c["measurements"]
                if m["stream"] != sname:
                    continue
                d = m["rel_defect_by_t"]
                ts = np.array(sorted(int(k) for k in d))
                ys = np.maximum(np.array([d[str(t)] for t in ts]), 1e-18)
                if m["gamma"] == 0.0:
                    ax.plot(ts, np.full(ts.size, top_floor), color=fs.LOG, lw=2.4, label=r"$\log$",
                            zorder=4, clip_on=False)
                elif m.get("at_float64_roundoff"):
                    roundoff_panels.add(j)  # defect and null both at machine epsilon: a zero, not a reading
                else:
                    ax.plot(ts, ys, lw=1.3, ls="--", color=fs.gamma_colour(m["gamma"]), label=rf"$\gamma={m['gamma']:g}$")
            ax.set_yscale("log")
            ax.set_xscale("log")
            ax.set_ylim(top_floor, 10.0)
            if j in roundoff_panels:
                ax.text(0.5, 0.5, "same as\nlog" if sname in collapsed else "all at\nnumerical zero",
                        transform=ax.transAxes, ha="center", va="center", fontsize=9, color="0.35")
            ax.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(-22, 6, 3)))
            if j == mid:
                ax.set_xlabel("truncation $t' < T$")
            if j == 0:
                ax.set_ylabel("relative defect at $t'$")
            kind = next(c["measurements"]["kind"] for c in cells if c["measurements"]["stream"] == sname)
            sub = ("outcome in\none bin" if sname in collapsed
                   else ("randomized\ncontrol" if "NEGATIVE" in kind else "real,\ntime series"))
            shown = {"fx_eurusd": "EUR/USD", "fx_usdjpy": "USD/JPY", "m4_hourly": "M4 hourly",
                     "criteo": "Criteo"}.get(sname, sname)
            ax.set_title(f"{shown}\n{sub}")
            ax.grid(True, alpha=0.25, which="both")
        # The maximum over t' of the top-row defect, divided by the 95th percentile of the same maximum over the
        # stream's own time shuffles, so a reading above the line at 1 exceeds at least 95% of the shuffles. The
        # p < 0.05 boundary is the next shuffle maximum up, at or above the line.
        for j, sname in enumerate(streams):
            ax = axes[1][j]
            xs, ys, cols, ro_x = [], [], [], []
            for c in cells:
                m = c["measurements"]
                if m["stream"] != sname or m["gamma"] == 0.0:
                    continue
                if m["at_float64_roundoff"]:
                    ro_x.append(m["gamma"])
                    continue
                xs.append(m["gamma"])
                ys.append(max(m["rel_defect_max"] / max(m["perm_null_q95"], 1e-300), 1e-3))
                cols.append(fs.gamma_colour(m["gamma"]))
            ax.axhspan(1e-3, 1.0, color="0.85", alpha=0.7, zorder=0)
            ax.axhline(1.0, color="0.35", lw=1.1, ls=":", zorder=2)
            if xs:
                o = np.argsort(xs)
                xs = np.array(xs)[o]
                ys = np.array(ys)[o]
                cols = [cols[k] for k in o]
                ax.plot(xs, ys, "-", color="0.55", lw=0.9, zorder=2)
                ax.scatter(xs, ys, c=cols, s=34, zorder=3, edgecolor="white", linewidth=0.5)
            if ro_x:
                # Defect and null both at round-off: their ratio is no reading, so no point is drawn. The gamma
                # range is set as for a panel with points, so the bottom panels share one x-range.
                lo, hi = min(ro_x), max(ro_x)
                ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
                ax.text(0.5, 0.21, "no reading:\ndefect and\nnull at\nround-off",
                        transform=ax.transAxes, ha="center", va="center", fontsize=9, color="0.35")
            ax.set_yscale("log")
            ax.set_ylim(1e-3, 1e3)
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
            ax.set_xticks([-1, 0, 1])
            if j == mid:
                ax.set_xlabel(r"CRRA parameter $\gamma$")
            if j == 0:
                ax.set_ylabel("max over $t'$ of defect /\n95th pct of own shuffle null")
                ax.text(0.03, 0.27, "not\ndistinguishable\nfrom the null", fontsize=8.5, va="center", color="0.3",
                        transform=ax.transAxes)
            ax.grid(True, alpha=0.25, which="both")
        src = next(j for j in range(len(streams)) if j not in roundoff_panels)
        handles, labels = axes[0][src].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, columnspacing=1.2,
                   handlelength=1.8)
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)
