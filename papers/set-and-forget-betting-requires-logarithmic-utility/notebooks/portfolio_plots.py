"""Figures of the universal-portfolio and growth-rate studies: drawn from the saved results only."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window; a desktop backend can shift text and axes
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, MaxNLocator

import figure_style as fs


def display_name(name: str) -> str:
    """Stream label as printed in the figure (the stored name is a file key)."""
    for src, shown in (("UCI-Wine-c", "UCI Wine, class "), ("UCI-Iris-c", "UCI Iris, class ")):
        if name.startswith(src):
            return shown + name[len(src):]
    if name.startswith("Synth-Ber-"):
        return f"Bernoulli({name[len('Synth-Ber-'):]})"
    return {"OpenML-BalanceScale-LvsR": "Balance Scale, L vs. R",
            "OpenML-PimaDiabetes": "Pima Diabetes"}.get(name, name)


def draw_universal_portfolio_regret(results: dict, path: Path) -> None:
    """A 4 x 3 grid of regret-vs-T curves, one panel per stream; the legend fills the twelfth slot.

    Printed at 6.3 in, the native width, so every nominal font size is the printed size.
    """
    datasets = list(results["datasets"].keys())
    n = len(datasets)
    cols = 3
    rows = (n + cols - 1) // cols
    rc = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9.5,
          "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(rows, cols, figsize=(6.3, 7.3), layout="constrained")
        axes = axes.flatten() if rows * cols > 1 else [axes]
        for i, name in enumerate(datasets):
            ax = axes[i]
            d = results["datasets"][name]
            paths = d["paths_orig"]
            t = np.array(paths["T"])
            # Cover's curve is wide and Kelly's thin on top of it: on four streams the two lie within about
            # log((K+1)/K) ≈ 0.010 nats at every step, and a curve of equal width would be hidden.
            ax.plot(t, paths["cover_regret_path"], "-", color=fs.UNIVERSAL_PORTFOLIO, lw=3.4, label="Cover UP")
            # The uniform-mixture path is the Beta(1,1) mixture, whose sequential form is the add-one
            # Kelly plug-in: the two coincide to float64 round-off, so they are drawn as one curve.
            ax.plot(t, paths["kelly_regret_path"], "-", color=fs.LOG, lw=1.0,
                    label="Kelly e-process = Bayes uniform mixture")
            for eta in ["0.5", "1.5"]:  # the ends of the tested range
                ax.plot(t, paths["hedge_regret_path"][eta], "--", lw=1.0,
                        color=fs.SERIES_B if eta == "0.5" else fs.SERIES_A, label=f"Hedge η={eta}")
            ax.set_title(f"{display_name(name)}\n(T={d['T']}, $p^*$={d['p_best_crp']:.2f},\n"
                         f"Cover log-log slope={d['cover_loglog_slope']:+.2f})", linespacing=1.15)
            if i + cols >= n:
                ax.set_xlabel("T")
            if i % cols == 0:
                ax.set_ylabel("regret (nats)")
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=12))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
            ax.grid(True, alpha=0.3)
        handles, labels = axes[0].get_legend_handles_labels()
        labels = [lab.replace("e-process = ", "e-process =\n") for lab in labels]
        for j in range(n, len(axes)):
            axes[j].axis("off")
        if n < len(axes):
            axes[n].legend(handles, labels, loc="center", frameon=False)
        for _ in range(8):
            fig.draw_without_rendering()
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)


def draw_growth_rate_convergence(results: dict, path: Path) -> None:
    """g(T) on log-log axes, one curve per Beta family, with BCa bands and slope guides.

    Printed at 5.5 in, the native width, so every nominal font size is the printed size.
    """
    rc = {"font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5,
          "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9}
    t_grid = results["T_grid"]
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(5.5, 3.9), layout="constrained")
        # Every curve is the plug-in Kelly e-process, so every curve takes the logarithm's colour; the marker shows
        # the Beta family from which each trajectory's rate p is drawn.
        styles = [("o", "white"), ("s", fs.LOG), ("^", "white"), ("D", fs.LOG), ("v", "white")]
        t_arr = np.array(t_grid, dtype=float)
        t_ref = np.array([t_grid[0], t_grid[-1]], dtype=float)
        for slope_target, lbl, col in [(-0.5, r"slope $-1/2$", "0.4"), (-1.0, r"slope $-1$", "0.68")]:
            y = 0.5 * (t_ref / t_ref[0]) ** slope_target
            ax.plot(t_ref, y, "--", color=col, lw=1.2, label=lbl)
        for fam, (marker, face) in zip(results["families"], styles):
            gs = np.array([row["gap_per_trajectory_mean"] for row in fam["rows"]])
            lo = np.array([row["gap_per_trajectory_ci_lo"] for row in fam["rows"]])
            hi = np.array([row["gap_per_trajectory_ci_hi"] for row in fam["rows"]])
            ax.fill_between(t_arr, np.clip(lo, 1e-6, None), np.clip(hi, 1e-6, None), color=fs.LOG, alpha=0.1, lw=0)
            ax.plot(t_arr, gs, "-", marker=marker, color=fs.LOG, mfc=face, mew=1.1, ms=5, lw=1.1,
                    label=f"{fam['name']}  slope={fam['slope_median']:+.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("T")
        ax.set_ylabel(r"$g(T) = \mathbb{E}\,|T^{-1}\log \widehat{E}_T - D_{\mathrm{KL}}|$  (nats)")
        ax.grid(True, which="both", alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        ref_legend = ax.legend(handles[:2], labels[:2], loc="upper right")
        ax.add_artist(ref_legend)
        ax.legend(handles[2:], labels[2:], loc="lower left")
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)
