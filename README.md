# Predicting electricity price spikes in Houston

Classifies whether the next hour's ERCOT real-time price in the Houston load zone (LZ_HOUSTON) will be a spike,
meaning above $100/MWh by default, or a scarcity hour (see "Labels" below). Every feature comes from earlier hours only. Models train on 2019 to 2023 with
time-ordered cross-validation and are scored once on 2024 to 2026. The main metric is PR-AUC, because spikes are rare.

## Data

The data is not in the repo (`data/` is ignored). Put the raw files in `data/raw/`:

- ERCOT historical real-time load zone and hub prices (files with `RTMLZHBSPP` in the name, `.xlsx`)
- ERCOT native load by weather zone (one `.xls`/`.xlsx` per year; the COAST column is used)

Wind and solar come from the EIA-930 API, which needs a free key in `.env` as `EIA_API_KEY=...`.

For the scarcity-hour label, also put EIA's daily Henry Hub spot price file in `data/raw/RNGWHHDd.xls` (EIA's
"Henry Hub Natural Gas Spot Price" page, Daily, Download Data (XLS File)). If the file is missing,
`fetch_gas_price.py` downloads the same series from the EIA API with your key instead.

## Labels

Every script takes the label as its first argument, and each label's files go in their own folder, so runs never
overwrite each other.

| Argument | A spike hour is... | Run folder |
|---|---|---|
| `100` (default) | price above $100/MWh | `data/processed/spike_100` |
| `200`, `1000`, ... | price above that $/MWh | `data/processed/spike_200`, ... |
| `scarcity` | price above 18 times the previous trading day's Henry Hub gas price | `data/processed/scarcity_hr18` |

The scarcity hour follows the ERCOT market monitor (Potomac Economics, State of the Market reports), which defines a
price spike as a price above an implied heat rate of 18 MMBtu/MWh times the gas price: above that line, prices exceed
the running cost of virtually every gas plant that is online. A flat $100 means something different when gas costs
$2 than when it costs $8 (2022), so the scarcity line moves with gas, from about $22 to $553/MWh in these years.

Details of the scarcity label:

- **Which gas price:** each hour uses the last Henry Hub trading day strictly before the hour's operating day, so the
  line is known before the hour starts. Weekends and holidays carry the last trading day forward. Timestamps are
  hour-ending, so midnight belongs to the day before.
- **Extra feature:** that same gas price is added as a 20th feature (`gas_price`), so the models know where the line
  sits. The GRU gets it next to the calendar terms. $100 runs keep their 19 features and are unchanged.
- **Baseline:** "last hour's price" flags a spike when the previous hour's price was above the line.
- **Extreme gas days:** on a few days gas was so expensive (Winter Storm Uri in 2021, $23.86; $30.72 on one day in
  2026) that the line rose above $400/MWh, so some $100 spikes are not scarcity hours. `compare_labels.py` lists them.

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

For the scarcity label:

```
python fetch_gas_price.py           # data/raw/RNGWHHDd.xls -> data/processed/henry_hub_daily.csv
python build_model_table.py scarcity
python train_models.py scarcity
python model_mixture.py scarcity
python rnn_model.py scarcity
python results_table.py scarcity
python compare_labels.py            # both labels side by side -> data/processed/label_comparison/
```

`compare_labels.py` needs both labels run through `results_table.py`. It shows each label's base rate, how many hours
the two labels share, the extreme gas days, and every model's test PR-AUC under each label next to its "lift"
(PR-AUC divided by the test base rate). PR-AUC rises with the base rate, so lift is the fairer number to compare
across labels.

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
