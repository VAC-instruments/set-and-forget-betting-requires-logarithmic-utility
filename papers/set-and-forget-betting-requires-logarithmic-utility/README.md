# Set-and-forget betting requires logarithmic utility

Reproduction code for the paper *Set-and-forget betting requires logarithmic utility* by
Akshay Balsubramani.

**Paper:** [paper/set-and-forget-betting-requires-logarithmic-utility.pdf](paper/set-and-forget-betting-requires-logarithmic-utility.pdf),
the white paper, rebuilt from the manuscript at each release. The paper is not yet on arXiv.

The log-optimal betting strategy for a distant horizon remains optimal when stopped at any
earlier horizon, for any positive martingale that the evidence follows. The paper proves that,
up to positive affine transformations, no other continuously differentiable, strictly concave
utility satisfying the Inada conditions has this property. In a complete market, log utility also
values side information at exactly its mutual information, whatever the initial wealth. Conversely, for a
finitely valued signal informative about the evidence, wealth-independence of that value forces
the logarithm, up to a positive affine transformation, among utilities meeting a curvature
condition. The paper's numerical studies run
on exactly solvable markets, on simulated streams and on real data.

The notebooks in `notebooks/` draw every computed figure in the paper, write its two results
tables, and record every computed number reported in its evaluation. The notebooks read only the
stored results in `results/`. They run no experiment, so each runs on a CPU in under a minute,
once Matplotlib has built its font cache on the first run. The scripts in `reproduce/` rerun the
studies that wrote those results (see [Rerunning the studies](#rerunning-the-studies)).

## Quick start

```bash
pip install -r requirements.txt
cd notebooks
for nb in [0-9]_*.py; do python "$nb"; done
```

Run the notebooks from `notebooks/`. No notebook reads another notebook's output, so any one can be
run alone. On Windows, run them one at a time: `python 1_rigidity_checks.py`, then
`2_side_information.py`, and so on to `6_constructions.py`.

The notebooks were recorded on Linux with Python 3.12 and the versions pinned in
`requirements.txt`, which installs on Python 3.10 to 3.14. CI reruns the notebooks on Linux, macOS
and Windows and compares the tables and numbers they write with the recorded ones.

Each notebook is a jupytext percent-format script, stored beside its executed copy (`.ipynb`),
which opens in Jupyter as it is. To rebuild a notebook from its script and keep its outputs, run
this in `notebooks/`:

```bash
pip install "jupytext==1.19.6" notebook
jupytext --update --to notebook 1_rigidity_checks.py
```

## Notebook outputs

Figures are PDF, written to `figures/`. Tables are LaTeX `tabular` fragments, written to
`tables/`; their captions are in the paper.

| Notebook | Subject | Figures | Tables | Numbers (`results/`) |
|---|---|---|---|---|
| `1_rigidity_checks.py` | The checks that separate the logarithm from the power utilities | `horizon_stability_gap`, `value_of_information_slope`, `triple_identification_bernoulli` | `numerical_checks` | `numbers_rigidity.json` |
| `2_side_information.py` | The value of side information on exactly solvable markets | `wealth_independence_converse` | | `numbers_side_information.json` |
| `3_universal_portfolio.py` | The finite-sample regret of the universal portfolio, and the growth rate of the plug-in Kelly e-process | `universal_portfolio_regret`, `growth_rate_convergence` | | `numbers_universal_portfolio.json` |
| `4_numeraire.py` | The finite-step correction to the Merton solution, numéraire dominance on one-minute FX bars, and the comparison of betting strategies on clinical and advertising trials | `merton_finite_step_cost`, `numeraire_dominance_fx_bars`, `numeraire_bakeoff` | `merton_finite_step_correction` | `numbers_numeraire.json` |
| `5_real_streams.py` | Real data streams: an A/B test, expert advice, a clinical trial replay, a sweep of CRRA exponents, and the truncation mismatch | `triple_identification_ab_stream`, `hedge_horizon_stability`, `hedge_horizon_optimality`, `anytime_power_clinical_replay`, `crra_gamma_sweep`, `real_truncation_mismatch` | | `numbers_real_streams.json` |
| `6_constructions.py` | Four of the worked constructions in the text, computed from their definitions | | | `numbers_constructions.json` |

Each `results/numbers_*.json` maps descriptive keys to the values reported in the paper, at full
precision. A value may include `at`, the words printed just before it in the paper.

## Layout

| Path | Contents |
|---|---|
| `notebooks/` | The notebooks, their executed copies and `OUTPUTS.json`, the record of each run. The helper module `figure_style.py` sets the shared colors. The helper module `reported.py` collects the reported numbers. The four plotting modules, `side_information_plots.py`, `portfolio_plots.py`, `numeraire_plots.py` and `streams_plots.py`, draw the figures of notebooks 2 to 5. |
| `reproduce/` | One script per study, which reruns the study and writes the stored results of the same name (see [Rerunning the studies](#rerunning-the-studies)). `betting_baselines.py` holds the betting strategies of the comparison in notebook 4, and its validation run (about 40 seconds) writes `results/betting_baselines_validation.json`. `criteo_stream_facts.py` reads the public Criteo file (a 311 MB download, about a minute) and writes `results/criteo_stream_facts.json`. `eprocess_common.py` holds the helpers shared by the real-data studies. |
| `data/` | `fetch_data.py`, which downloads the public data that the real-data studies read, except the HistData.com bars, and checks each download against the data the stored results were computed from. `data/README.md` lists the files. |
| `results/` | The stored results read by the notebooks, and the numbers they write. `results/README.md` describes every file. |
| `figures/` | The figures, as the notebooks write them. |
| `tables/` | The results tables, as the notebooks write them. |
| `requirements.txt` | The pinned packages. |
| `smoke_test.py` | Checks the code in `reproduce/` against anchors computed by a different route. The anchors are relative entropy, `psi(r) = r I(r)` for the power utilities, the sign of the horizon-stability gap, and the value of side information under the logarithm on one market, with its limit under the power utilities as gamma -> 0. They also include the triple-identification gaps at the null rate, the zeros of the truncation mismatch on markets with independent increments and its sign on the mixed market, the log-optimal constant bet, the plug-in log e-process and the offset of the subsample rule of the Criteo script. The null normalization is checked on a copy of its formula in `smoke_test.py`. Run `python smoke_test.py`: it prints `SMOKE PASS` and exits 0. |
| `tests/` | Runs `smoke_test.py` under pytest. |

`notebooks/OUTPUTS.json` lists, for each notebook run, the SHA-256 of every input it read and
every file it wrote, and the package versions it ran with. To check a rerun, compare the SHA-256 of
each output with the recorded one. On another system, compare the tables and numbers, since a
figure's bytes can differ between systems.

## Stored results and their sources

Every file in `results/` other than the `numbers_*.json` files holds the results of one study, as
the study's script in `reproduce/` writes them. The six `_cells` files hold, under a `cells` key,
the rows a script writes one per line. The notebooks need no data beyond
`results/`.

The real-data results were computed from these public datasets:

- The Criteo Uplift Prediction Dataset, version 2.1 (Diemert, Betlei, Renaudin and Amini, 2018),
  through a 300,000-row subsample: every 40th row of the first 12 million rows of the file.
- One-minute bars of four currency pairs (EUR/USD, GBP/USD, USD/JPY, AUD/USD) for 2023, from
  HistData.com.
- The hourly series of the M4 Forecasting Competition (Makridakis, Spiliotis and Assimakopoulos,
  2020).
- The colon adjuvant-chemotherapy trial (Moertel et al., 1990) and the Diabetic Retinopathy Study
  (Huster, Brookmeyer and Self, 1989), as the `colon` and `diabetic` datasets of the R package
  `survival`.
- The Wine and Iris datasets of the UCI Machine Learning Repository, and the Balance Scale and
  Pima Indians Diabetes datasets from OpenML, read as binary streams.

The other results come from exactly solvable markets, geometric Brownian motion, and simulated
streams: Bernoulli streams, a three-point law (the check of the betting baselines) and Gaussian
data scored by Gaussian experts (the control of the learning-rate study). They need no data.

## Rerunning the studies

Each study has a script in `reproduce/`. Run the scripts from this folder. A study script writes
its results to a folder under the system's temporary directory, or to the folder that `--out-dir`
names. Where a script offers `--smoke`, it runs a reduced
configuration. Three scripts write into `results/` themselves: `rigidity_diagnostics.py`,
`betting_baselines.py` and `criteo_stream_facts.py`. Their `--out` option sends the file
elsewhere. The real-data studies read `data/`. `python data/fetch_data.py all` downloads every
file they read except the HistData.com bars, and `data/README.md` says how to download those.
`universal_portfolio_regret.py` fetches its two OpenML datasets itself when they are not already
in `data/openml/`.

| Script | Stored results | Run time |
|---|---|---|
| `rigidity_diagnostics.py` | `rigidity_diagnostics.json` | seconds |
| `side_information_exact_markets.py` | `side_information_exact_markets.json`, `side_information_exact_markets_cells.json` | about 30 seconds |
| `universal_portfolio_regret.py` | `universal_portfolio_regret.json` | about 12 minutes |
| `growth_rate_convergence.py` | `growth_rate_convergence.json` | seconds |
| `merton_finite_step_gbm.py` | `merton_finite_step_gbm.json`, `merton_finite_step_quadrature.json` | about a minute |
| `numeraire_dominance_fx_bars.py` | `numeraire_dominance_fx_bars.json`, `numeraire_dominance_fx_bars_cells.json` | under a minute |
| `numeraire_bakeoff.py` | `numeraire_bakeoff.json`, `numeraire_bakeoff_cells.json` | about 2 minutes |
| `triple_identification_ab_stream.py` | `triple_identification_ab_stream.json` | seconds |
| `hedge_horizon_stability.py` | `hedge_horizon_stability.json` | under a minute |
| `hedge_horizon_optimality.py` | `hedge_horizon_optimality.json` | under a minute |
| `clinical_replay_power.py` | `clinical_replay_power.json`, `clinical_replay_power_cells.json` | seconds |
| `crra_gamma_sweep.py` | `crra_gamma_sweep.json`, `crra_gamma_sweep_cells.json` | seconds |
| `real_truncation_mismatch.py` | `real_truncation_mismatch.json`, `real_truncation_mismatch_cells.json` | about a minute |

The run times are those of a four-core cloud container. A rerun reproduces the stored values apart
from floating-point error. That error can reach every digit of a value that is zero in exact
arithmetic and, in a difference of nearly equal numbers, the sixth significant digit. A value that
an optimizer returns agrees within the optimizer's tolerance.
An endpoint of a bootstrap percentile interval in `triple_identification_ab_stream.json` can move
by up to about 2e-4, since a change in the last digits can change which resample falls at the
percentile.
