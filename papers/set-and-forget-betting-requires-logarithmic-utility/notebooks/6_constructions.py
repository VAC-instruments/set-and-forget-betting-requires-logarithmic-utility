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
# # The worked constructions
#
# The paper states several small constructions with numbers in them. This notebook takes four of them. It
# computes each number from its definition, checks the property the paper claims for the construction, and
# records the number with the words printed just before it. It reads no stored result.
#
# 1. A utility whose $\psi(r)=rI(r)$ is periodic in $\log r$, on the lattice $r2^{\mathbb{Z}}$.
# 2. The utility that shows the curvature condition cannot be dropped: a periodic $\psi$ on the lattice
#    $r\rho^{\mathbb{Z}}$, with $\rho$ the root of $\rho^2+\rho^3=1$, and a binary signal with likelihood ratios
#    in $\rho^{\mathbb{Z}}$.
# 3. The relative-return relation $X\preceq Y\iff\mathbb{E}[X/Y]\le 1$, which is not transitive.
# 4. A drawdown constraint, under which the log-optimal first bet depends on the horizon.
#
# The numbers go to `../results/numbers_constructions.json`, at full precision. Run it from this directory.

# %% [markdown]
# Before the first run, install the pinned packages from this folder: `pip install -r ../requirements.txt`.

# %%
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from reported import Reported, floor_to

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # running inside Jupyter
    ROOT = Path.cwd().parent
RES = ROOT / "results"
N = Reported()
MAIN = "log_anytime"  # named after the paper's main source file, which is not in this repository


def strictly_decreasing_inverse_marginal(eps: float, nu: float, n: int = 200_001) -> bool:
    """Whether I(r) = (1 + eps sin(nu log r)) / r is strictly decreasing, checked over one period of log r.

    I'(r) r^2 = -(1 + eps sin t) + eps nu cos t with t = nu log r, so it suffices to scan t over one period.
    """
    t = np.linspace(0.0, 2.0 * math.pi, n)
    return bool(np.all(-(1.0 + eps * np.sin(t)) + eps * nu * np.cos(t) < 0.0))


def binary_entropy(q: float) -> float:
    """Entropy of a Bernoulli(q) variable, in nats."""
    return -q * math.log(q) - (1.0 - q) * math.log(1.0 - q)


# %% [markdown]
# ## 1. A periodic $\psi$ on the lattice $r2^{\mathbb{Z}}$
#
# A deflator whose steps are $1/2$ and $2$ relates $\psi$ only along each lattice $r2^{\mathbb{Z}}$, so
# $\psi(r)=1+\varepsilon\sin(2\pi\log_2 r)$ solves its equation at every scale. It is $rI(r)$ for a strictly concave
# utility exactly when $I(r)=\psi(r)/r$ is strictly decreasing, that is for
# $0<\varepsilon\le(1+\nu^2)^{-1/2}$ with $\nu=2\pi/\ln 2$: the derivative is
# $r^{-2}\,(\varepsilon(\nu\cos t-\sin t)-1)$ and $\max_t(\nu\cos t-\sin t)=\sqrt{1+\nu^2}$.
# The paper's simpler sufficient condition $\varepsilon<0.1$ is that bound rounded down.

# %%
nu_2 = 2.0 * math.pi / math.log(2.0)
eps_bound_2 = (1.0 + nu_2**2) ** -0.5
assert strictly_decreasing_inverse_marginal(0.999 * eps_bound_2, nu_2)
assert not strictly_decreasing_inverse_marginal(1.001 * eps_bound_2, nu_2)
eps_simple = floor_to(eps_bound_2, 1)
assert eps_simple < eps_bound_2
print(f"nu = {nu_2:.4f}; bound on epsilon {eps_bound_2:.6f}; the simpler condition epsilon < {eps_simple:g}")
N.put(MAIN, "lattice_two_epsilon_bound", eps_bound_2, at="(2\\pi/\\ln 2)^{2})^{-1/2}\\approx")
N.put(MAIN, "lattice_two_epsilon_simple", eps_simple, at="\\log_2 r)$ with $0<\\varepsilon<")

# %% [markdown]
# ## 2. The curvature condition cannot be dropped
#
# $\rho\in(0,1)$ is the root of $\rho^2+\rho^3=1$, $\nu=2\pi/\log(1/\rho)$, and
# $I(r)=r^{-1}(1+\varepsilon\sin(\nu\log r))$ with $0<\varepsilon<(1+\nu^2)^{-1/2}$. An event $A$ has probability
# $\rho^2$, and the binary signal $G$ has $P(G=1\mid\mathcal F_T)=\rho^2$ on $A$ and $\rho^5$ off $A$.
# The signal depends on $\mathcal F_T$ only through $A$, so $I(\mathcal F_T;G)=h(P(G=1))-\mathbb E[h(P(G=1\mid A))]$
# with $h$ the binary entropy. The check below confirms the paper's statement that every likelihood ratio of the
# signal is an integer power of $\rho$.

# %%
rho = brentq(lambda r: r**2 + r**3 - 1.0, 0.1, 1.0, xtol=1e-15)
nu_rho = 2.0 * math.pi / math.log(1.0 / rho)
eps_bound_rho = (1.0 + nu_rho**2) ** -0.5
assert strictly_decreasing_inverse_marginal(0.999 * eps_bound_rho, nu_rho)
assert not strictly_decreasing_inverse_marginal(1.001 * eps_bound_rho, nu_rho)

p_a = rho**2
p_g_on, p_g_off = rho**2, rho**5
p_g = p_a * p_g_on + (1.0 - p_a) * p_g_off
mutual_info = binary_entropy(p_g) - (p_a * binary_entropy(p_g_on) + (1.0 - p_a) * binary_entropy(p_g_off))
assert mutual_info > 0.0

# Likelihood ratios P(G = g | A or not A) / P(G = g), each an integer power of rho.
ratios = {
    "G=1 on A": p_g_on / p_g,
    "G=1 off A": p_g_off / p_g,
    "G=0 on A": (1.0 - p_g_on) / (1.0 - p_g),
    "G=0 off A": (1.0 - p_g_off) / (1.0 - p_g),
}
for name, ratio in ratios.items():
    power = math.log(ratio) / math.log(rho)
    assert abs(power - round(power)) < 1e-9, (name, power)
    print(f"likelihood ratio {name}: rho^{round(power)}")

print(f"rho = {rho:.6f}, nu = {nu_rho:.4f}, (1 + nu^2)^(-1/2) = {eps_bound_rho:.6f}, I(F_T; G) = {mutual_info:.6f} nats")
N.put(MAIN, "curvature_counterexample_rho", rho, at="numerically, $\\rho\\approx")
N.put(MAIN, "curvature_counterexample_nu", nu_rho, at="$\\nu\\approx")
N.put(MAIN, "curvature_counterexample_epsilon_bound", eps_bound_rho, at="(1+\\nu^2)^{-1/2}\\approx")
N.put(MAIN, "curvature_counterexample_mutual_information", mutual_info, at="$I(\\F_T;G)\\approx")

# %% [markdown]
# ## 3. The relative-return relation is not transitive
#
# $X\preceq Y$ if and only if $\mathbb E[X/Y]\le 1$. With $Y$ taking the values $1.8$ and $0.2$ with equal
# probability and $X=Y^2$: $\mathbb E[X/Y]=\mathbb E[Y]=1$, so $X\preceq Y\preceq 1$, while $\mathbb E[X]>1$.

# %%
y_values = np.array([1.8, 0.2])
y_probs = np.array([0.5, 0.5])
x_values = y_values**2
e_x_over_y = float(np.sum(y_probs * x_values / y_values))
e_y = float(np.sum(y_probs * y_values))
e_x = float(np.sum(y_probs * x_values))
assert e_x_over_y <= 1.0 + 1e-12 and e_y <= 1.0 + 1e-12 and e_x > 1.0
print(f"E[X/Y] = {e_x_over_y:.4f}, E[Y] = {e_y:.4f}, E[X] = {e_x:.4f}")
N.put(MAIN, "non_transitive_high_value", y_values[0], at="taking the values $")
N.put(MAIN, "non_transitive_low_value", y_values[1], at="taking the values $1.8$ and $")
N.put(MAIN, "non_transitive_mean_of_square", e_x, at="while $\\E[X]=")

# %% [markdown]
# ## 4. A drawdown constraint makes the first bet depend on the horizon
#
# A risky asset doubles or halves at each step, with probabilities $0.6$ and $0.4$, and wealth must stay above
# $(1-\delta)$ times its running maximum, with $\delta=1/2$. Starting from a running maximum, a fraction $f$ of
# wealth in the asset leaves $1-f/2$ after a loss, so the constraint is $f\le 2\delta$ at the first step.
#
# One step: the log-optimal fraction is the Kelly fraction $2p-q$, inside the constraint.
#
# Two steps: after a gain, wealth is again at its running maximum and the second step repeats the one-step problem.
# After a loss, wealth $w=1-f/2$ sits below the maximum, and the second-step fraction $g$ must keep
# $w(1-g/2)\ge 1/2$. The value of each $f$ is computed by dynamic programming, with a bounded search at each step.

# %%
p_up, p_down = 0.6, 0.4
up_return, down_return = 1.0, -0.5  # the asset doubles or halves
delta = 0.5


def best_step(cap: float) -> tuple[float, float]:
    """The log-optimal fraction in [0, cap] for one step, and its expected log growth."""
    def neg_growth(g: float) -> float:
        return -(p_up * math.log1p(g * up_return) + p_down * math.log1p(g * down_return))
    res = minimize_scalar(neg_growth, bounds=(0.0, cap), method="bounded", options={"xatol": 1e-13})
    return float(res.x), -float(res.fun)


first_cap = delta / -down_return
one_step_fraction, one_step_growth = best_step(first_cap)
assert abs(one_step_fraction - (2 * p_up - p_down)) < 1e-6


def two_step_value(f: float) -> float:
    after_gain = math.log1p(f * up_return) + one_step_growth
    w = 1.0 + f * down_return
    cap = max((w - (1.0 - delta)) / (w * -down_return), 0.0)
    after_loss = math.log(w) + best_step(cap)[1]
    return p_up * after_gain + p_down * after_loss


res = minimize_scalar(lambda f: -two_step_value(f), bounds=(0.0, first_cap), method="bounded",
                      options={"xatol": 1e-13})
two_step_fraction = float(res.x)

# The same fraction in closed form: when the loss-state constraint binds, a loss followed by a loss ends at the
# floor 1/2, and a loss followed by a gain ends at 3w - 1, so the first-order condition is
# p_up / (1 + f) = p_down * p_up * 1.5 / (2 - 1.5 f).
closed_form = brentq(lambda f: p_up / (1 + f) - p_down * p_up * 1.5 / (2 - 1.5 * f), 0.0, 1.0)
assert abs(two_step_fraction - closed_form) < 1e-6 and abs(closed_form - 2.0 / 3.0) < 1e-12
print(f"first-step fraction: one-step horizon {one_step_fraction:.6f}, two-step horizon {two_step_fraction:.6f}")
N.put(MAIN, "drawdown_up_probability", p_up, at="with probabilities $")
N.put(MAIN, "drawdown_down_probability", p_down, at="with probabilities $0.6$ and $")
N.put(MAIN, "drawdown_one_step_fraction", one_step_fraction, at="at the first step is $")
N.put(MAIN, "drawdown_two_step_fraction", two_step_fraction, at="when the horizon is one step and $")

# %%
N.write(RES / "numbers_constructions.json")
print((RES / "numbers_constructions.json").read_text())
