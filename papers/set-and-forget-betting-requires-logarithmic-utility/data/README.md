# Data

The notebooks need no data: they read only `results/`. The scripts in `reproduce/` that rerun the
real-data studies read the files below from this folder. None of the files is committed.
`fetch_data.py` downloads them and checks each against the SHA-256 of the file the stored results
were computed from:

```bash
python data/fetch_data.py all        # Rdatasets, M4, the Criteo subsample and OpenML
python data/fetch_data.py histdata   # checks the HistData.com files you downloaded
python data/fetch_data.py check      # checks the CSV files present (not the OpenML cache)
```

| File | Source | Read by |
|---|---|---|
| `colon_rct.csv` | the `colon` dataset of the R package `survival`, from Rdatasets | `clinical_replay_power.py`, `crra_gamma_sweep.py`, `numeraire_bakeoff.py`, `real_truncation_mismatch.py` |
| `diabetic_rct.csv` | the `diabetic` dataset of the R package `survival`, from Rdatasets | `numeraire_bakeoff.py` |
| `criteo_uplift_subset.csv` | every 40th row of the first 12 million rows of the Criteo Uplift Prediction Dataset, version 2.1 (the treatment, conversion and visit columns); `fetch_data.py` reads the 311 MB file to write it | `triple_identification_ab_stream.py`, `numeraire_bakeoff.py`, `real_truncation_mismatch.py` |
| `M4_Hourly-train.csv` | the hourly training series of the M4 Forecasting Competition | `hedge_horizon_stability.py`, `hedge_horizon_optimality.py`, `real_truncation_mismatch.py` |
| `openml/` | the OpenML datasets `balance-scale` and `diabetes`, version 1, cached by scikit-learn | `universal_portfolio_regret.py` |
| `DAT_ASCII_EURUSD_M1_2023.csv`, `DAT_ASCII_GBPUSD_M1_2023.csv`, `DAT_ASCII_USDJPY_M1_2023.csv`, `DAT_ASCII_AUDUSD_M1_2023.csv` | the 2023 one-minute bars (Generic ASCII, M1) of four currency pairs from HistData.com, downloaded by hand from the site's download form (see `fetch_data.py`) | `numeraire_dominance_fx_bars.py`, and the EUR/USD and USD/JPY files `real_truncation_mismatch.py` |
