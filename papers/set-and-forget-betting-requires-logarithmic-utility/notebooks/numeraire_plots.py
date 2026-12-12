"""Figures of the numéraire studies: drawn from the saved results only."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window; a desktop backend can shift text and axes
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, ScalarFormatter

import figure_style as fs


def draw_merton_cost(results: dict, path: Path) -> None:
    """The log-wealth cost E[log X*_T] - E[log X^(rho)_T] of each CRRA investor against its fraction
    deviation, at the finest step.

    One curve per horizon, with a slope-2 guide. Printed at 4.3 in, the native width.
    """
    cells = [c for c in results["results"] if c.get("exit_status") == "ok"]
    horizons = sorted({c["measurements"]["T"] for c in cells})
    dt_min = min(c["measurements"]["dt"] for c in cells)
    pi_star = float(results["kelly_fraction"])
    rc = {"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
          "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(4.3, 3.9), layout="constrained")
        allx, ally = [], []
        for i, t_h in enumerate(horizons):
            cell = next((c for c in cells if c["measurements"]["T"] == t_h
                         and abs(c["measurements"]["dt"] - dt_min) < 1e-12), None)
            if cell is None:
                continue
            ps = cell["measurements"]["per_strategy"]
            base = ps["logopt_disc"]["mean_log_wealth_disc"]
            pts = sorted((abs(ps[k]["pi"] - pi_star), base - ps[k]["mean_log_wealth_disc"])
                         for k in ps if k.startswith("crra_"))
            fx = np.array([p[0] for p in pts])
            ex = np.array([p[1] for p in pts])
            slope = float(np.polyfit(np.log(fx), np.log(ex), 1)[0])
            color = plt.cm.cividis(0.05 + 0.8 * i / max(len(horizons) - 1, 1))  # horizons are ordered
            ax.plot(fx, ex, marker="s", ms=4, lw=1.4, color=color, label=rf"$T={t_h:g}$ yr (slope $={slope:.2f}$)")
            allx.append(fx)
            ally.append(ex)
        ax_all = np.concatenate(allx)
        ay_all = np.concatenate(ally)
        gx0 = math.sqrt(ax_all.min() * ax_all.max())
        gy0 = math.exp(np.median(np.log(ay_all)))
        xr = np.array([ax_all.min(), ax_all.max()])
        ax.plot(xr, gy0 * (xr / gx0) ** 2.0, ls=":", lw=1.0, color="#000000", alpha=0.7, label=r"slope $=2$ guide")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.5, 1, 2, 4])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"fraction deviation $|\pi_\rho-\pi^{*}|$")
        ax.set_ylabel("log-wealth cost\n" r"$\mathbb{E}[\log X^{*}_T]-\mathbb{E}[\log X^{(\rho)}_T]$")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
                  columnspacing=1.0, handlelength=1.6)
        for _ in range(8):
            fig.draw_without_rendering()
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)


def draw_fx_dominance(results: dict, path: Path) -> None:
    """Out-of-sample realized E[X / X_hat] per comparator with block-bootstrap intervals.

    Printed at 4.3 in, the native width.
    """
    agg = results["numeraire_dominance_outofsample"]
    keys = list(agg.keys())
    rc = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
          "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5}
    with plt.rc_context(rc):
        fig, ax1 = plt.subplots(1, 1, figsize=(4.3, 3.75), layout="constrained")
        xpos = np.arange(len(keys))
        means = [agg[k]["mean_rel_return_pooled"] for k in keys]
        los = [agg[k]["mean_rel_return_pooled"] - agg[k]["ci_lo"] for k in keys]
        his = [agg[k]["ci_hi"] - agg[k]["mean_rel_return_pooled"] for k in keys]
        yerr = np.abs(np.vstack([los, his]))

        def bar_colour(k: str) -> str:
            if k.startswith("crra_"):  # a CRRA comparator takes the colour of its exponent gamma = 1 - rho
                return fs.gamma_colour(fs.gamma_of_rho(float(k.replace("crra_", ""))))
            return {"adaptive_numeraire": fs.SERIES_A}.get(k, fs.NEUTRAL)

        ax1.bar(xpos, means, yerr=yerr, capsize=3, color=[bar_colour(k) for k in keys], ecolor="#222222")
        ax1.axhline(1.0, color="#000000", ls="--", lw=1.2, label="dominance line $\\mathbb{E}[X/\\widehat{X}]=1$")
        im = results["insample_dominance"]["max_realized_ratio"]
        ax1.axhline(im, color="#009E73", ls=":", lw=1.2, label=f"in-sample max ratio ({im:.3f})")
        shown = {"crra_0.25": "CRRA\n$\\rho=0.25$\n($\\gamma=0.75$)", "crra_0.5": "CRRA\n$\\rho=0.5$\n($\\gamma=0.5$)",
                 "crra_1.5": "CRRA\n$\\rho=1.5$\n($\\gamma=-0.5$)", "crra_2": "CRRA\n$\\rho=2$\n($\\gamma=-1$)",
                 "buy_and_hold": "buy\nand\nhold", "adaptive_numeraire": "adaptive\nnuméraire"}
        ax1.set_xticks(xpos)
        ax1.set_xticklabels([shown.get(k, k) for k in keys], fontsize=8.5, rotation=0)
        ax1.set_ylabel(r"realized $\mathbb{E}[X/\widehat{X}]$ (out-of-sample)")
        ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3))
        for _ in range(8):
            fig.draw_without_rendering()
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)


def draw_bakeoff(res: dict, path: Path) -> None:
    """Anytime power against the number of paired observations, one panel per stream.

    Printed at 6.3 in, the native width.
    """
    eff = [k for k in res["trajectory"] if k.endswith("|effect")]
    order = ["kelly_oracle", "wald_correct", "grapa", "agrapa", "ons", "univ_portfolio", "mixture_laplace",
             "wald_misspec"]
    crra = [k for k in res["anytime_power_at_T"][eff[0].split("|")[0]] if k.startswith("crra_")]
    cols = {
        "kelly_oracle": fs.LOG, "wald_correct": fs.LOG, "grapa": fs.GRAPA, "agrapa": fs.AGRAPA, "ons": fs.ONS,
        "univ_portfolio": fs.UNIVERSAL_PORTFOLIO, "mixture_laplace": fs.MIXTURE, "wald_misspec": fs.WALD_MISSPEC,
    }
    n = len(eff)
    rc = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
          "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(6.3, 4.15), layout="constrained")
        top, bottom = fig.subfigures(2, 1, height_ratios=[3.25, 0.9])
        axes = top.subplots(1, max(n, 1), squeeze=False, sharey=True)
        method_name = {"kelly_oracle": "Kelly (oracle)", "wald_correct": "Wald (correct)",
                       "wald_misspec": "Wald (mis-specified)", "grapa": "GRAPA", "agrapa": "aGRAPA",
                       "ons": "ONS", "univ_portfolio": "universal portfolio", "mixture_laplace": "mixture (Laplace)"}
        stream_name = {"colon": "colon", "criteo_visit": "Criteo visit", "criteo_conversion": "Criteo conversion",
                       "diabetic": "diabetic"}
        # The correctly specified Wald and the oracle log bet coincide at every horizon on every stream.
        merged = all(np.array_equal(np.array(res["trajectory"][q]["tests"]["kelly_oracle"]),
                                    np.array(res["trajectory"][q]["tests"]["wald_correct"])) for q in eff)
        if merged:
            method_name["kelly_oracle"] = "Kelly (oracle) = Wald (correct)"
        for j, key in enumerate(eff):
            ax = axes[0][j]
            tr = res["trajectory"][key]["tests"]
            for k in order:
                if k not in tr or (merged and k == "wald_correct"):
                    continue
                pp = np.array(tr[k])
                ts = np.arange(1, pp.size + 1)
                ax.plot(ts, pp, color=cols.get(k, "#999"), lw=2.0 if k == "kelly_oracle" else 1.3,
                        ls="-" if k != "wald_misspec" else "--", label=method_name.get(k, k.replace("_", " ")),
                        zorder=3 if k == "kelly_oracle" else 2)
            for k in crra:
                pp = np.array(tr[k])
                ts = np.arange(1, pp.size + 1)
                ax.plot(ts, pp, color=fs.gamma_colour(float(k.replace("crra_", ""))), lw=1.1, ls=":",
                        label=k.replace("crra_", "CRRA $\\gamma$=").replace("=-", "=−"))
            ax.set_xscale("log")
            if j == 0:
                ax.set_ylabel(r"anytime power $P[\mathrm{rejected\ by\ }t]$")
            ax.set_title(stream_name.get(key.split("|")[0], key.split("|")[0].replace("_", " ")))
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, alpha=0.25)
        top.supxlabel("horizon $t$ (paired observations)", fontsize=9.5)
        handles, labels = axes[0][0].get_legend_handles_labels()
        bottom.legend(handles, labels, loc="center", ncol=3, frameon=False, columnspacing=1.0, handlelength=1.6)
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)
