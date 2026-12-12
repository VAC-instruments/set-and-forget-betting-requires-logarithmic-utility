"""The figure of the wealth-independence study: drawn from the saved results only."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # no window; a desktop backend can shift text and axes
import matplotlib.pyplot as plt
import numpy as np

import figure_style as fs


def draw_wealth_independence(results: dict, path: Path) -> None:  # noqa: PLR0915
    """(a) V_T(x)/V_T(1) on one market for six utilities.

    (b) The relative spread r_V of every cell on the discrete markets with informative G and of the three sine cells
    of the Gaussian market; on the trivial markets, where r_V is undefined, abs_V_max / abs_uF_max instead.
    """

    okabe = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
    cells = results["cells"]
    # The rootD markets are built so that D(nu) = 0 at their frequency nu; the one with the larger nu is shown.
    root_markets = sorted((m for m in results["markets"] if m["kind"] == "rootD"), key=lambda m: -m["nu"])
    assert root_markets, "the results carry no rootD market"
    rep_market = root_markets[0]["market"]
    rep_nu = root_markets[0]["nu"]
    # Sized for its \includegraphics width (0.97\linewidth = 6.3 in): the native width is
    # the printed width, so every nominal font size here is the printed size (>= 9 pt).
    # Each legend sits below its own panel; at the printed size neither panel has an empty
    # region that holds it.
    rc = {"font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
          "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9}
    with plt.rc_context(rc):
        # Panel (b) is the wider one: it carries six categories.
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 4.6), layout="constrained",
                                 width_ratios=[1.0, 1.4])
        ax = axes[0]
        show = [
            ("log", "log", fs.LOG, "-", "o"),
            ("crra_0.5", r"CRRA $\gamma=0.5$", fs.gamma_colour(0.5), "-", "o"),
            ("crra_-1", r"CRRA $\gamma=-1$", fs.gamma_colour(-1.0), "-", "o"),
            ("mix_1.5_3", r"sum of powers", fs.SERIES_B, "-", "o"),
        ]
        by = {(c["market"], c["utility"]): c for c in cells}
        x = np.array(results["x_grid"])
        for uid, lab, col, ls, mkr in show:
            c = by.get((rep_market, uid))
            if c is None:
                continue
            V = np.array(c["V_decoupled"])
            ax.plot(x, V / V[0], ls, color=col, lw=1.8, marker=mkr, ms=3.5, label=lab)
        for nu_i, col, ls, mkr in ((rep_nu, okabe[6], "--", "s"), (1.0, okabe[7], ":", "^")):
            if nu_i is None:
                continue
            sc = [c for c in cells if c["market"] == rep_market and c["family"] == "sine" and c["in_class"]
                  and c["nu"] is not None and abs(c["nu"] - nu_i) < 1e-12]
            if not sc:
                continue
            c = max(sc, key=lambda c: c["eps"])
            V = np.array(c["V_decoupled"])
            tag = r", $D(\nu)=0$" if rep_nu is not None and abs(nu_i - rep_nu) < 1e-12 else ""
            ax.plot(x, V / V[0], ls, color=col, lw=1.8, marker=mkr, ms=3.5,
                    label=rf"single-log-frequency profile," "\n" rf"$\nu={nu_i:g}$, $\varepsilon={c['eps']:g}${tag}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        # Every decade of x labelled (the automatic locator would skip alternate decades on this
        # narrow axis).
        ax.xaxis.set_major_locator(mpl.ticker.LogLocator(base=10, numticks=12))
        ax.set_xlabel(r"starting value $x$")
        ax.set_ylabel(r"$V_T(x;U)\,/\,V_T(1;U)$")
        ax.set_title("(a) one market, six utilities")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))

        ax = axes[1]
        root_nu = {m["market"]: m["nu"] for m in results["markets"] if m["kind"] == "rootD"}

        def at_root(c: dict) -> bool:
            return c["market"] in root_nu and c["nu"] is not None and abs(c["nu"] - root_nu[c["market"]]) < 1e-12

        groups = [
            ("log", lambda c: c["family"] == "log" and not c["market"].startswith("trivial")),
            ("CRRA", lambda c: c["family"] == "crra" and not c["market"].startswith("trivial")),
            ("sums of powers", lambda c: c["family"] == "mix" and not c["market"].startswith("trivial")),
            ("profile,\n$D(\\nu)\\neq0$", lambda c: c["family"] == "sine" and c["in_class"]
             and not c["market"].startswith("trivial") and not at_root(c)),
            ("profile,\n$D(\\nu)=0$", lambda c: c["family"] == "sine" and c["in_class"] and at_root(c)),
            ("independent $G$\n(any $U$)", lambda c: c["market"].startswith("trivial")),
        ]
        # A spread below the threshold counts as wealth-independent. Its computed size is not
        # drawn as a number: every such cell sits in the shaded band under the threshold.
        thresh = 1e-10
        band_y = 1.4e-11
        rng = np.random.default_rng(0)
        for i, (lab, pred) in enumerate(groups):
            sel = [c for c in cells if pred(c)]
            for c in sel:
                if c["market"].startswith("trivial"):
                    val = c["abs_V_max"] / max(c["abs_uF_max"], 1e-300)
                else:
                    val = c["rV_decoupled"]
                val = val if val >= thresh else band_y
                binom = ("F_T" in c["market"]) or ("_b2_" in c["market"])
                col = okabe[6] if binom else okabe[5]
                ax.scatter(i + rng.uniform(-0.18, 0.18), val, s=9, color=col, alpha=0.75, lw=0)
        col_d0 = [g[0] for g in groups].index("profile,\n$D(\\nu)=0$")
        for c in (results.get("p4c") or {}).get("cells", []):
            if c["family"] == "sine":
                ax.scatter(col_d0 + rng.uniform(-0.18, 0.18),
                           c["rV_decoupled"] if c["rV_decoupled"] >= thresh else band_y, s=26,
                           marker="D", color=fs.NEUTRAL, lw=0)
        ax.scatter([], [], s=12, color=okabe[6], label="binomial market (SM fails)")
        ax.scatter([], [], s=12, color=okabe[5], label="4- or 8-point market (SM fails)")
        ax.scatter([], [], s=22, marker="D", color=fs.NEUTRAL, label="Gaussian market (SM holds)")
        ax.axhspan(2e-12, thresh, color="0.85", alpha=0.7, zorder=0)
        ax.axhline(thresh, color="0.4", lw=0.8, ls="--")
        ax.text(2.0, band_y, "wealth-independent", fontsize=9, ha="center", va="center", color="0.3")
        ax.set_yscale("log")
        ax.set_ylim(2e-12, 30.0)
        ax.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0])
        ax.minorticks_off()
        ax.set_xticks(range(len(groups)))
        # One line each, tilted: side by side the six labels are wider than their columns.
        ax.set_xticklabels([g[0].replace("\n", " ") for g in groups], fontsize=9,
                           rotation=30, ha="right", rotation_mode="anchor")
        ax.set_ylabel(r"$r_V$ (last column: relative size of $V_T$)")
        ax.set_title("(b) by utility and market")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.36))
        # Constrained layout re-flows around a legend hung below a panel. Run it to its fixed
        # point before saving.
        for _ in range(8):
            fig.draw_without_rendering()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, metadata=fs.PDF_METADATA)
    plt.close(fig)
