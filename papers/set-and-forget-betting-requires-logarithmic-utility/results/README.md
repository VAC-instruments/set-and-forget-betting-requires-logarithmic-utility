# Stored results

Every file is JSON. The stored results listed below are the inputs of the notebooks, which write
the `numbers_*.json` files. Most entries name the script in `../reproduce/` that computes the file.
A key that names a quantity in the paper uses the paper's symbols
spelled out: `gamma` is the exponent of the power utility `U(x) = x^gamma / gamma`, `eta` a
learning rate, `T` a horizon, `p0` a null rate. In three files, `gamma` or the number in a
`crra_` key is not the exponent:

- In `merton_finite_step_gbm.json`, both `gamma` in a key name and the number in each `crra_`
  key stand for the relative risk aversion rho. The power utility's exponent is then 1 - rho.
  The Merton fraction is pi*/rho.
- In `numeraire_dominance_fx_bars.json` and `numeraire_dominance_fx_bars_cells.json`, the number
  in each `crra_` key under `numeraire_dominance_outofsample` or `comparators` is rho, and so are
  the `gammas` of `shortfall_identity`. In the second file, the in-sample ratios keep gamma under
  the same names. `config.gammas` lists the four values, which serve as rho out of sample and as
  gamma in sample.

Some other keys reuse a symbol of the paper for another quantity. In `crra_gamma_sweep.json`,
`beta` is the tilt exponent 1/(1 - gamma). The paper's beta is gamma/(gamma - 1). In
`side_information_exact_markets.json`, `rho` is the ratio of the two dual parameters,
y_T^G / y_T. It is not a risk aversion.

Most summaries also record `smoke` (false for the full configuration), `substitution_flag` (false
when the study read the real data) and the wall time of the computation in seconds.

## Inputs of `1_rigidity_checks.py`

| File | Contents |
|---|---|
| `rigidity_diagnostics.json` | Written by `../reproduce/rigidity_diagnostics.py`. `growth_rate` compares the empirical growth rate of the growth-rate-optimal e-variable on Bernoulli streams with its relative entropy. `horizon_stability_gap` gives the mean absolute horizon-stability gap of the power utilities, with BCa intervals and a dense grid of exponents. `value_of_information_sweep` gives the log-wealth slope of the value of side information on exactly solvable markets. `triple_identification` gives the three triple-identification gaps on Bernoulli streams. `truncation_mismatch` gives the truncation mismatch on three markets. Each section records its `config`. |

## Inputs of `2_side_information.py`

| File | Contents |
|---|---|
| `side_information_exact_markets.json` | Written by `../reproduce/side_information_exact_markets.py`. The value of side information under the logarithm and other utilities, at a grid of initial wealths (`x_grid`), on exactly solvable markets (`markets`) and a Gaussian market (`gaussian_market`). One record per market and utility in `cells`, holding the value at each wealth. The script's checks `P0` to `P10` are recorded in `verdicts`, with their tolerances in `thresholds`. Among them are the signs of the conditional Jensen gap (`jensen_signs`) and the psi-gap profiles (`psi_gap_profiles`) on every market built to a mutual information of at least 0.05. The checks also cover a direct numerical optimization on two small markets (`p0`) and the two eight-point markets whose side information has D(nu) = 0 (`p4b_search`, with their cell probabilities `q` in `markets`). |
| `side_information_exact_markets_cells.json` | The same study, one row per market, utility and formulation: `decoupled`, the value against the decoupled extension that the converse theorem uses, and `per_g`, the value for an insider who meets one budget equation for each value of the signal. The Gaussian market adds one row per utility, computed by adaptive quadrature. |

## Inputs of `3_universal_portfolio.py`

| File | Contents |
|---|---|
| `universal_portfolio_regret.json` | Computed by `../reproduce/universal_portfolio_regret.py`. The finite-sample regret of the Kelly e-process with the add-one plug-in and of Cover's universal portfolio against the best constant-rebalanced portfolio in hindsight, on eight binary streams from UCI and OpenML datasets and three synthetic Bernoulli streams, each over 200 reshuffles. |
| `growth_rate_convergence.json` | Computed by `../reproduce/growth_rate_convergence.py`. The growth rate of the plug-in Kelly e-process against the relative entropy, over horizons from 20 to 10,000, for alternatives drawn from five Beta families, with the fitted decay slope of the gap and the gap at `T = 1000`. |

## Inputs of `4_numeraire.py`

| File | Contents |
|---|---|
| `merton_finite_step_gbm.json` | Computed by `../reproduce/merton_finite_step_gbm.py`, which also writes the next file. Monte Carlo on geometric Brownian motion (`mu = 0.05`, `sigma = 0.2`, `r = 0`), one record per horizon and step size: mean log wealth and wealth ratios of the discrete-step log-optimal benchmark, the continuous Kelly fraction, four CRRA investors and buy-and-hold, with intervals over antithetic pairs. |
| `merton_finite_step_quadrature.json` | The same market by deterministic Gauss-Hermite quadrature: the growth-rate gap per unit time and the benchmark fraction at each step size, with the fitted log-log slopes. |
| `numeraire_dominance_fx_bars.json` | Computed by `../reproduce/numeraire_dominance_fx_bars.py`. Numéraire dominance on one-minute bars of four currency pairs in 2023: the out-of-sample realized `E[X / X_hat]` of each comparator with moving-block bootstrap intervals, and the in-sample maximum ratio. `n_one_step_bets_total` counts one-step bets: the 1,290,210 minute bars give 1,290,190 bets, because a pair's first bar has no return and a block's first return has no earlier return to bet against. `shortfall_identity_fit` is the least-squares line of the realized shortfall 1 - `E[X / X_hat]` of the CRRA comparators against its closed form, `0.5 sigma^2 (pi - pi*)^2` times the path length, pooled over the cells. `headline` summarizes the in-sample and out-of-sample comparisons. |
| `numeraire_dominance_fx_bars_cells.json` | The same study, one record per currency pair and block, with `n_one_step_bets` for each. |
| `numeraire_bakeoff.json` | Computed by `../reproduce/numeraire_bakeoff.py`. Anytime power and type-I error of the oracle log bet, the Wald tests, GRAPA, aGRAPA, ONS, the universal portfolio, the Laplace mixture and the CRRA constant bets on four endpoints, with the power trajectory over 600 paired observations. The endpoints come from two randomized trials and the Criteo pool of randomized advertising tests: colon, Criteo visit and conversion, and diabetic retinopathy. |
| `numeraire_bakeoff_cells.json` | The same study, one record per stream and regime: the effect cell of each endpoint, and a null cell for each arm, which pairs the arm with itself. Each record holds every test's power path, power at the horizon and rejection times, and the oracle bets. |
| `betting_baselines_validation.json` | Written by `../reproduce/betting_baselines.py`: the betting strategies checked on a three-point law whose log-optimal bet is known, and their rejection rates under a null. |

## Inputs of `5_real_streams.py`

| File | Contents |
|---|---|
| `triple_identification_ab_stream.json` | Computed by `../reproduce/triple_identification_ab_stream.py`. The triple-identification gaps on the first 200,000 treatment-arm events of the Criteo subsample, at five null base rates, with BCa intervals and their trajectory over the stream. `fingerprint_role_break` holds the mean size of each gap over the five base rates, for each power utility. |
| `criteo_stream_facts.json` | Written by `../reproduce/criteo_stream_facts.py` from the public file. It holds the number of rows in the file (`file`), the arm counts and the visit rate by block of the subsample (`subsample`), and the conversion rate over windows of the stream with the first crossings of the plug-in log e-process (`stream`). The key `stream.first_crossing_by_null_multiple_gamma_0.25` holds the first crossings of the e-process tilted toward the power utility with gamma = 0.25, built as in `../reproduce/triple_identification_ab_stream.py`. |
| `hedge_horizon_stability.json` | Computed by `../reproduce/hedge_horizon_stability.py`. The learning-rate horizon-stability gap of exponential weights on the first 200 M4 hourly series with a panel of 10 forecasters, per learning rate, with block-bootstrap intervals. `bayes_mixture_coincidence_max_abs_logvalue_diff` is the largest difference between the cumulative log-value of exponential weights at eta = 1 and that of the Bayes mixture, over the first five series. |
| `hedge_horizon_optimality.json` | Computed by `../reproduce/hedge_horizon_optimality.py`. The regret of exponential weights at each learning rate and horizon on the same series, the learning rate that minimizes it at each horizon, and a well-specified control. |
| `clinical_replay_power.json` | Computed by `../reproduce/clinical_replay_power.py`. Anytime power and type-I error on replays of the colon trial, for the log bet, the uniform-prior mixture, CRRA bets and a mis-specified Wald test, with the power trajectory. Each CRRA series is keyed by its gamma; `crra_tilt_convention` records the tilt applied to the plug-in Kelly e-variable `E_star`. The seed of each arm's replays is in `config.cell_seeds`. |
| `clinical_replay_power_cells.json` | The same replays, one record per trial arm, with each test's power path, power at the horizon and rejection times. |
| `crra_gamma_sweep.json` | Computed by `../reproduce/crra_gamma_sweep.py`. Anytime power over a sweep of the CRRA exponent: for the plug-in Kelly bet tilted by the exponent, on replays of the colon trial (`armA_tilt`), and for the CRRA constant bet on the paired-difference design (`armB_fraction`), with the log bet for reference (`reference_log`). `headline` records the script's checks `P1`, `P2` and `P3`, the largest type-I rate over every arm and exponent, and the log and gamma = 0.5 powers. `per_cell` holds the rows of the next file. |
| `crra_gamma_sweep_cells.json` | The same sweep, one row per exponent in each arm. |
| `real_truncation_mismatch.json` | Computed by `../reproduce/real_truncation_mismatch.py`. The truncation defect of each power utility on five real streams (two currency pairs, M4 hourly, colon, Criteo), with permutation nulls. `per_cell` holds one record per stream and exponent. Each stream's `kind` describes that stream. The paper reads no control from the Criteo stream. Its row order is not exchangeable. Both of its outcomes fall in one bin in every regime state, so its defect at every exponent equals the log defect, zero in exact arithmetic. `headline` records the largest log defect, and counts the non-log cells that exceed their own null, for the three time series and for the colon and Criteo streams. |
| `real_truncation_mismatch_cells.json` | The rows of `per_cell`, one per stream and exponent. |

## Outputs of the notebooks

`numbers_rigidity.json`, `numbers_side_information.json`, `numbers_universal_portfolio.json`,
`numbers_numeraire.json`, `numbers_real_streams.json` and `numbers_constructions.json` map
descriptive keys to the values reported in the paper, at full precision. Each group is named after a
source file of the paper (`_in`). Those files are not in this repository. A value may include `at`,
the words printed just before it, so it counts only where it is printed. The group
`numeraire-dominance-hf-tick` holds the numbers of Appendix L.8, the study on one-minute FX bars.
