"""Colours shared by the paper's figures.

Guides (slope lines, thresholds, reference levels) get their colours in each figure's own code, not from
NEUTRAL.

Where a figure colours by utility, the logarithm (log utility, the Kelly and
log-optimal processes, the Bayes point eta = 1) is black, and a power utility
U_gamma(x) = x**gamma / gamma takes its colour from its exponent gamma on one
fixed sequential scale, so a member has the same colour in each such figure.
Some figures colour by something else, such as the market, the horizon, the
formulation or a measured value, or draw a whole family as one curve; there these
colours do not apply. Named comparison methods take
the categorical colours below. Nothing here touches a computed value.
"""

from __future__ import annotations

import numpy as np

LOG = "#000000"  # log utility, Kelly (oracle or plug-in), the log-optimal process, eta = 1
UNIVERSAL_PORTFOLIO = "#56B4E9"  # Cover's universal portfolio
WALD_MISSPEC = "#D55E00"  # the deliberately mis-specified Wald test
GRAPA = "#E69F00"
AGRAPA = "#CC79A7"
ONS = "#F0E442"
MIXTURE = "#777777"  # the Laplace or uniform-prior mixture
NEUTRAL = "#555555"  # a family drawn as one curve, buy-and-hold, the Gaussian market
SERIES_A = "#0072B2"  # a single-figure series that is none of the roles above
SERIES_B = "#009E73"

# Okabe-Ito categorical palette.
OKABE = {
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
    "grey": "#999999",
}

# gamma -> position on viridis. Fixed nodes for the members the paper draws; an exponent between two
# nodes is interpolated linearly, and an exponent below -1 or above 2 takes the colour of the nearest end node.
_GAMMA_NODES = ((-1.0, 0.00), (-0.5, 0.13), (0.25, 0.29), (0.5, 0.45), (0.75, 0.61), (1.5, 0.77), (2.0, 0.90))

#: PDF metadata without a creation date.
PDF_METADATA = {"CreationDate": None}


def gamma_position(gamma: float) -> float:
    xs = [g for g, _ in _GAMMA_NODES]
    ys = [p for _, p in _GAMMA_NODES]
    return float(np.interp(float(gamma), xs, ys))


def gamma_colour(gamma: float) -> str:
    """The colour of the power utility with exponent ``gamma``."""
    import matplotlib
    from matplotlib.colors import to_hex

    return to_hex(matplotlib.colormaps["viridis"](gamma_position(gamma)))


def gamma_of_rho(rho: float) -> float:
    """Relative risk aversion rho and the exponent: U(x) = x**(1 - rho) / (1 - rho), gamma = 1 - rho."""
    return 1.0 - float(rho)
