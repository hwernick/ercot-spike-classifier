# Predicting electricity price spikes in Houston

Classifies whether the next hour's ERCOT real-time price in the Houston load zone (LZ_HOUSTON) will be a spike,
meaning above $100/MWh by default. Every feature comes from earlier hours only. Models train on 2019 to 2023 with
time-ordered cross-validation and are scored once on 2024 to 2026. The main metric is PR-AUC, because spikes are rare.

## Data

The data is not in the repo (`data/` is ignored). Put the raw files in `data/raw/`:

- ERCOT historical real-time load zone and hub prices (files with `RTMLZHBSPP` in the name, `.xlsx`)
- ERCOT native load by weather zone (one `.xls`/`.xlsx` per year; the COAST column is used)

Wind and solar come from the EIA-930 API, which needs a free key in `.env` as `EIA_API_KEY=...`.

## Run order

```
python build_houston_hourly.py      # prices + load  -> data/processed/houston_hourly.csv
python fetch_wind_solar.py          # + EIA wind/solar -> data/processed/houston_hourly_full.csv
python build_model_table.py 100     # 19 past-hour features + spike label -> spike_100/model_table.csv
python train_models.py 100          # baselines, logistic, random forest, boosting -> model_results.csv
python model_mixture.py 100         # forest + boosting model mixture -> model_mixture_comparison.csv
python rnn_model.py 100             # GRU on the past 168 hours -> rnn_results.csv
python results_table.py 100         # everything in one table, with a noise check -> results_table.csv
```

Plots: `make_slide_plots.py`, `model_mixture_plot.py`, `group_importance.py`, `threshold_sensitivity.py`
(the last one needs `build_model_table.py` and `train_models.py` run at 100, 200 and 1000).
`random_forest_tuning.py` searches forest settings on training CV. `findThreshold.py` counts spike hours by year.

Packages: pandas, numpy, scikit-learn, matplotlib, openpyxl, requests, python-dotenv, and torch for the GRU.

## Models

- **Baselines:** never spike, and last hour's price (persistence).
- **Standard ML:** logistic regression, random forest, gradient boosting, on the 19-feature table.
- **Model mixture:** a weighted average of the forest's and boosting's probabilities, with the weight chosen on
  training CV. It was first called an "ensemble", but in ML that word usually means bagging or boosting, so it is
  now called a model mixture.
- **GRU (recurrent network):** time-series data has models built for it, so `rnn_model.py` adds one. It reads the
  previous 168 hours of price, load, net load, wind and solar, then adds the calendar terms of the hour being
  predicted. It uses the same rows, label, split, folds, cutoff rule and metrics as the other models, with scaling
  fit on training hours only. It runs with 3 seeds; its row is the mean, and `test_pr_auc_seed_sd` shows the spread.

`results_table.py` also tests whether each model's gap to the random forest is bigger than the noise, by resampling
the test years in whole weeks. A gap whose 95% range includes zero is marked "too small to call".
