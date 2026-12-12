# Set-and-forget betting requires logarithmic utility

This repository contains the paper *Set-and-forget betting requires logarithmic utility* and the code that reproduces its computed figures, its
results tables and the computed numbers of its evaluation. The paper is not yet on arXiv. Its PDF is
[`papers/set-and-forget-betting-requires-logarithmic-utility/paper/set-and-forget-betting-requires-logarithmic-utility.pdf`](papers/set-and-forget-betting-requires-logarithmic-utility/paper/set-and-forget-betting-requires-logarithmic-utility.pdf).

## The paper

A log-optimal betting strategy planned for a distant horizon stays optimal when stopped at
any earlier horizon, whatever positive martingale the evidence follows. The paper's findings:

- Up to positive affine transformations, no other continuously differentiable, strictly
  concave utility satisfying the Inada conditions has this property. This extends to every
  positive martingale a classical result for serially correlated returns in a Markov economy.
- For a simple null hypothesis, the log-optimal e-variable is the only optimal e-variable of
  such a utility whose optimality survives every truncation of every data stream.
- In a complete market, log utility values side information at exactly its mutual information,
  whatever the initial wealth. Conversely, for a finitely valued signal informative about the evidence,
  wealth-independence of that value forces the logarithm, among utilities meeting a curvature
  condition. Every strictly concave power utility meets that condition.
- The code computes the horizon-stability gap, the wealth-dependence of the value of side
  information, and the shortfalls of an e-variable from the growth-rate-optimal, numéraire and
  log-dominance roles. Each vanishes identically under the logarithm. On informative data,
  each is nonzero at every power utility at which it is computed. For the shortfalls,
  informative means an alternative other than the null. For the value of side information, it
  means a signal that depends on the evidence. These computations check the code and
  illustrate the theorems. They add no evidence for the theorems.
- The evaluation also runs on small real streams. On one-minute currency bars, numéraire
  dominance holds in sample and degrades out of sample once the log-optimal fraction is
  estimated. On the arm of a colon-trial replay with an effect, the plug-in Kelly e-process
  reaches anytime power 0.998, against 0.790 for the power utility with exponent 0.5. A
  mis-specified Wald test rejects earlier on that arm, after 59.6 patients on average
  against 73.8. On the M4 hourly
  expert-advice streams, the learning rate that minimizes regret sits away from η = 1, the
  Bayesian rate, at every horizon past the shortest.

## Reproducing the paper

The notebooks read only stored results and run no experiment. Each takes under a minute on a
CPU once Matplotlib has built its font cache. They rewrite the folder's figures, tables and
numbers files in place. The scripts in `reproduce/` rerun the paper's studies.
`data/fetch_data.py` downloads the public data they read, except the HistData.com bars,
which the folder's `data/README.md` says how to download by hand.

```bash
cd papers/set-and-forget-betting-requires-logarithmic-utility
pip install -r requirements.txt
python smoke_test.py
cd notebooks
for nb in [0-9]_*.py; do python "$nb"; done
```

The [folder's README](papers/set-and-forget-betting-requires-logarithmic-utility/README.md) lists what each notebook writes, the script
and run time of each study, and the public datasets behind the stored results.

## Citing

To cite the paper, use the `CITATION.cff` in [its folder](papers/set-and-forget-betting-requires-logarithmic-utility). To cite the software,
use [`CITATION.cff`](CITATION.cff).

## Contributing

Bug reports and pull requests are welcome: see [`CONTRIBUTING.md`](CONTRIBUTING.md). To report
a security problem, follow [`SECURITY.md`](SECURITY.md).

## License

The code is under the [MIT license](LICENSE). That license does not cover the PDF under
`papers/*/paper/`, which stays the author's copyright.

By Akshay Balsubramani. [vac.bio](https://vac.bio)
