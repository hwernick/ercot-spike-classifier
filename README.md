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
| `scarcity` | price above both 18 times the previous trading day's Henry Hub gas price and $100 | `data/processed/scarcity_hr18_floor100` |
| `scarcity_nofloor` | price above 18 times that gas price, with no floor | `data/processed/scarcity_hr18` |

The scarcity hour follows the ERCOT market monitor (Potomac Economics, State of the Market reports), which defines a
price spike as a price above an implied heat rate of 18 MMBtu/MWh times the gas price: above that line, prices exceed
the running cost of virtually every gas plant that is online. A flat $100 means something different when gas costs
$2 than when it costs $8 (2022), so the scarcity line moves with gas, from about $22 to $553/MWh in these years.

The default scarcity label adds a $100 floor: an hour counts only if its price is above both 18 x gas and $100. The
market monitor applies 18 x gas to the ERCOT-wide load-weighted average price, which swings less than the Houston
zone. With cheap gas in 2023 and 2024, 18 x gas fell to about $40, so without a floor 9.2% of test hours counted and
81% of them were priced under $100 (median $65): ordinary evening prices, not scarcity. With the floor, 1.8% of test
hours count. The floor is the low end of the fixed thresholds used in spike papers ($100 to $300). Since 18 x gas is
above $100 in only 2.3% of test hours (but 14.5% of training hours, mostly 2021 and 2022), the floored label is close
to the $100 label in the test years and differs mainly on expensive-gas days. `scarcity_nofloor` keeps the
market monitor's rule as it is, for comparison.

Details of the scarcity label:

- **Which gas price:** each hour uses the last Henry Hub trading day strictly before the hour's operating day, so the
  line is known before the hour starts. Weekends and holidays carry the last trading day forward. Timestamps are
  hour-ending, so midnight belongs to the day before.
- **Extra feature:** that same gas price is added as a 20th feature (`gas_price`), so the models know where the line
  sits. The GRU gets it next to the calendar terms. $100 runs keep their 19 features and are unchanged.
- **Baseline:** "last hour's price" flags a spike when the previous hour's price was above the line (18 x gas, or the
  floor if higher).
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
python compare_labels.py            # all three labels side by side -> data/processed/label_comparison/
```

For the no-floor version, run the same steps with `scarcity_nofloor` in place of `scarcity`.

`compare_labels.py` needs `100`, `scarcity_nofloor` and `scarcity` all run through `results_table.py`. It shows each
label's base rate, how many hours each scarcity label shares with the $100 label, the extreme gas days, and every model's test PR-AUC under each label next to its "lift"
(PR-AUC divided by the test base rate). PR-AUC rises with the base rate, so lift is the fairer number to compare
across labels.

Plots: `make_slide_plots.py`, `model_mixture_plot.py`, `group_importance.py`, `threshold_sensitivity.py`
(the last one needs `build_model_table.py` and `train_models.py` run at 100, 200 and 1000).
`random_forest_tuning.py` searches forest settings on training CV. `findThreshold.py` counts spike hours by year.

Packages: pandas, numpy, scikit-learn, matplotlib, openpyxl, requests, python-dotenv, and torch for the GRU,
`meta_months.py` and `meta_zones.py`.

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

## Meta-learning: each month as a task

`meta_months.py` asks whether a model that has *learned how to adapt* does better on a new month, after seeing only
that month's first week, than a model that was simply trained on every past hour and then fine-tuned on the same week.

```
python build_model_table.py 100 && python train_models.py 100 && python meta_months.py 100
python build_model_table.py scarcity && python train_models.py scarcity && python meta_months.py scarcity
```

- **Task:** one calendar month (by operating day, so hour-ending midnight belongs to the day before). The model adapts
  on days 1 to 7 and is scored on day 8 to the end of the month. Every model is scored on exactly those hours, so the
  forest and persistence numbers here differ a little from the full-test numbers above.
- **Months:** meta-training uses the 59 training months (February 2019 to December 2023; January 2019 has no full
  first week after the 168-hour lags). Test is the 33 months from January 2024 to September 2026. December 2025's
  first week has only 121 hours in the data, so it adapts on those.
- **Meta net:** a small net (two hidden layers of 64) on the same features as the other models, with prices on a signed
  log scale. Reptile (Nichol, Achiam and Schulman, 2018): copy the shared weights, take K plain gradient steps on a
  random 7-day stretch of a training month, do this for 5 months, and move the shared weights part of the way toward
  the average of the copies; 4,000 times. At test time it takes the same K steps on the month's first week.
- **Plain net:** the same net trained the usual way (Adam) on all training hours, then fine-tuned on the first week.
  It gets the same search over fine-tuning learning rate and K as the meta net gets, so neither is favoured.
- **Settings:** chosen once on 2023 (train on 2019 to 2022, score 2023 months the same way), then everything is
  retrained on 2019 to 2023. The search is in `meta_months/tuning_2023.csv`.
- **Also scored:** both nets with no week at all (what the week adds), the random forest and persistence from
  `train_models.py` (neither sees the week).
- **Noise:** 5 seeds per net (mean and spread), and the same week-block resampling as `results_table.py` for the gap
  to the forest and for meta net minus plain net. Results are also split by whether week 1 had a spike, and by month.

Outputs in `<run folder>/meta_months/`: `results.csv`, `meta_vs_plain.csv`, `by_seed.csv`, `by_month.csv`,
`tuning_2023.csv`, `test_predictions.csv`.

### Results (December 2026 run)

Test PR-AUC on the day-8-onward hours of the 33 test months (seed mean, with the seed spread for the nets):

| Model | $100 label (base rate 2.3%) | Scarcity label (base rate 9.4%) |
|---|---|---|
| Meta net, adapted on week 1 | 0.488 (sd 0.005) | 0.692 (sd 0.013) |
| Meta net, no week | 0.475 (sd 0.030) | 0.554 (sd 0.062) |
| Plain net, fine-tuned on week 1 | 0.505 (sd 0.017) | 0.707 (sd 0.007) |
| Plain net, no week | 0.492 (sd 0.020) | 0.656 (sd 0.009) |
| Random forest | 0.609 | 0.595 |
| Last hour's price | 0.602 | 0.684 |

- **Learning to adapt did not beat plain fine-tuning.** Meta net minus plain net: -0.019 on $100 (95% interval -0.046
  to 0.005, too small to call) and -0.012 on scarcity (-0.020 to -0.003, plain net better).
- **The first week does help on the scarcity label:** fine-tuning lifts the plain net from 0.656 to 0.707, and the
  meta net from 0.554 to 0.692. On $100 the week adds little, partly because 15 of the 33 test months have no $100
  spike in their first week.
- **On $100 the forest is still best:** every net is below it (week-block intervals all exclude zero).
- **On scarcity the nets that see the week beat the forest** by about 0.11 to 0.12, and the fine-tuned plain net beats
  last hour's price by 0.032 (95% interval 0.011 to 0.053).
- Likely reason meta-learning has little to add: every month comes from the same zone, so a net trained on all past
  hours already covers the range of months it will see. Holding out a whole zone (each ERCOT zone as a task) gives
  meta-learning more room, since the held-out zone is truly new.
- The scarcity label here is the one on `tune-random-forest` at the time of the run: price above 18 times the previous
  trading day's Henry Hub price, with no price floor.

## Meta-learning: each zone as a task

`meta_zones.py` asks the same question as `meta_months.py` across places instead of time. A model has to start
predicting spikes in an ERCOT load zone it was never trained on, with only that zone's last 30 days of data. Does a net
that learned across the other zones how to adapt quickly (Reptile) beat the same net trained the usual way on the
other zones and fine-tuned on those 30 days?

```
python build_zone_hourly.py         # every load zone's price + weather-zone load -> data/processed/zones_hourly.csv.gz
python build_model_table.py 100 && python meta_zones.py 100
python build_model_table.py scarcity && python meta_zones.py scarcity
python meta_zones.py 100 90         # optional second argument: the adapt window in days (default 30)
```

`build_zone_hourly.py` reads the raw ERCOT real-time load-zone prices (`*RTMLZHBSPP*.xlsx`) and native load by weather
zone (`*load*.xls*`). Its hours are labelled one hour later than `houston_hourly_full.csv`; `meta_zones.py` shifts them
back and drops the repeated fall hour, and then Houston's prices and load match the existing file exactly (largest
price difference half a cent). It rebuilds Houston's model table with the zone data and checks it against
`model_table.csv` before it trains anything.

- **Zones:** Houston, North, South and West are each held out in turn. Austin (AEN), San Antonio (CPS), LCRA and
  Rayburn are only ever training zones.
- **Features:** the usual 19 (20 with gas for scarcity), built from each zone's own price. ERCOT gives load by weather
  zone, so zone load is approximate: Houston = Coast, North = North + North Central + East, South = South + South
  Central, West = West + Far West, Austin, San Antonio and LCRA = South Central, Rayburn = North Central. Wind and solar
  are statewide. Load and net load are divided by the zone's mean load (training zones over 2019 to 2023, the held-out
  zone over its adapt window only) so zones of different size are comparable.
- **Meta net:** the same small net as `meta_months.py`. Reptile, 3,000 times: pick 5 random 30-day stretches from
  random training zones, take K gradient steps on each, move the shared weights toward their average. At test time
  it takes the same K steps on the held-out zone's last 30 days of 2023.
- **Plain net:** the same net trained with Adam on every training-zone hour, then fine-tuned on the same 30 days.
- **Forests:** the usual forest settings, trained on the other zones, on the 30 days only, and, as a reference, on the
  held-out zone's own 2019 to 2023 (what five years of local data buy). Persistence as in `train_models.py`.
- **Settings:** chosen once per label with North held out, training through 2022, adapting on North's last 30 days of
  2022 and scoring 2023 (`tuning_2023.csv`). Then everything is retrained through 2023 and scored on each held-out
  zone's hours from January 2024 to September 2026.
- **Noise:** 5 seeds per net; gaps to the fine-tuned plain net use the same week-block resampling as the other scripts.

Outputs in `<run folder>/meta_zones/adapt_30d/`: `results.csv`, `by_seed.csv`, `tuning_2023.csv`,
`zone_base_rates.csv`, `test_predictions_<ZONE>.csv`.

### Results (December 2026 run)

Test PR-AUC on each held-out zone's 2024 to September 2026 hours (nets are the average of 5 seeds):

| $100 label | Houston | North | South | West |
|---|---|---|---|---|
| Base rate | 2.2% | 2.7% | 2.7% | 4.1% |
| Meta net, adapted on 30 days | 0.541 | 0.611 | 0.658 | 0.557 |
| Meta net, not adapted | 0.535 | 0.604 | 0.652 | 0.534 |
| Plain net, fine-tuned on 30 days | 0.509 | 0.591 | 0.638 | 0.463 |
| Forest, other zones only | **0.620** | **0.692** | **0.708** | 0.608 |
| Forest, 30 days only | 0.258 | 0.324 | 0.392 | 0.603 |
| Forest, zone's own 2019 to 2023 | 0.589 | 0.683 | 0.698 | **0.702** |
| Last hour's price | 0.584 | 0.659 | 0.688 | 0.658 |

| Scarcity label ($100 floor) | Houston | North | South | West |
|---|---|---|---|---|
| Base rate | 1.8% | 2.2% | 2.3% | 3.7% |
| Meta net, adapted on 30 days | 0.486 | 0.544 | 0.617 | 0.464 |
| Meta net, not adapted | 0.480 | 0.538 | 0.610 | 0.457 |
| Plain net, fine-tuned on 30 days | 0.462 | 0.553 | 0.609 | 0.388 |
| Forest, other zones only | 0.464 | 0.546 | 0.614 | 0.488 |
| Forest, 30 days only | 0.181 | 0.253 | 0.304 | 0.452 |
| Forest, zone's own 2019 to 2023 | 0.469 | 0.521 | 0.596 | 0.582 |
| Last hour's price | **0.497** | **0.577** | **0.626** | **0.603** |

- **Unlike months, here the meta net beats the plain net.** On $100 it is ahead in all four zones (meta minus plain
  +0.032 Houston, +0.020 North, +0.020 South, +0.093 West; every 95% interval above zero). On scarcity it is ahead in
  Houston (+0.024, interval 0.001 to 0.046) and West (+0.075, 0.060 to 0.091); North and South are too close to call.
- **Most of that edge is a better starting point, not the 30 days.** The meta net is already ahead before it adapts;
  the 30-day adaptation adds about +0.005 to +0.02 (small but above zero in 7 of 8 cases). Fine-tuning barely moves
  the plain net. The meta net is also more stable across seeds (sd about 0.01 outside West, against 0.03 to 0.09 for the
  plain net).
- **But a forest trained only on the other zones beats every net on $100**, and on Houston, North and South it even
  edges out a forest trained on the zone's own five years. Spike patterns transfer well between zones in the same
  grid, and West (the most different zone) is the only one where local history clearly wins.
- **On scarcity, last hour's price is best in every zone,** and no learned model clearly beats it.
- 30 days of a zone's own data alone are not enough to train a forest, except in West, where spikes are frequent.
- Caveat: settings were picked on 2023 with North held out, where the plain net was slightly ahead of the meta net
  (0.753 against 0.735 on $100), so the test-period lead for the meta net was not something the tuning chased.
- The scarcity label here is the one on `tune-random-forest` at the time of the run: price above both 18 times the
  previous trading day's Henry Hub price and $100.
