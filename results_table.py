# One results table for every model: train_models.py (baselines, logistic, forest, boosting), model_mixture.py and
# rnn_model.py. Each row has training CV PR-AUC (mean and spread across the 5 time-ordered folds) and the test-year
# metrics. The last columns say whether each model's test PR-AUC gap to the random forest is bigger than the noise.
#
# Noise check: the test hours are resampled in whole weeks (spikes cluster, so single hours aren't independent),
# 2000 times, and the forest-minus-model PR-AUC gap is recomputed each time. If the middle 95% of those gaps includes
# zero, the difference is marked "too small to call".
#
# Run after train_models.py, model_mixture.py and rnn_model.py:  python results_table.py [threshold]

import sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from run_config import parse_run
RUN = parse_run()["run"]   # "100" (default), another $ threshold, or "scarcity"
N_BOOT = 2000
COLS = ["model", "cv_pr_auc", "cv_pr_auc_sd", "test_pr_auc", "test_pr_auc_seed_sd", "test_roc_auc",
        "test_f1", "test_precision", "test_recall", "hours_flagged"]

base = pd.read_csv(f"{RUN}/model_results.csv")
rnn = pd.read_csv(f"{RUN}/rnn_results.csv")

mix = pd.read_csv(f"{RUN}/model_mixture_comparison.csv")
mix = mix[mix["model"].str.startswith("model mixture")].copy()
mix_folds = pd.read_csv(f"{RUN}/model_mixture_fold_scores.csv")["model_mixture"]
mix["cv_pr_auc"] = round(mix_folds.mean(), 4)
mix["cv_pr_auc_sd"] = round(mix_folds.std(ddof=0), 4)

table = pd.concat([base, mix, rnn], ignore_index=True).reindex(columns=COLS)

# Test-year probabilities for every model, lined up hour by hour
preds = pd.read_csv(f"{RUN}/test_predictions.csv", parse_dates=["timestamp"])
mix_p = pd.read_csv(f"{RUN}/model_mixture_predictions.csv", parse_dates=["timestamp"])
rnn_p = pd.read_csv(f"{RUN}/rnn_predictions.csv", parse_dates=["timestamp"])
assert (preds["timestamp"].values == mix_p["timestamp"].values).all()
assert (preds["timestamp"].values == rnn_p["timestamp"].values).all()
preds[mix["model"].iloc[0]] = mix_p["model_mixture"].values
# For the GRU, the gap uses the seed-averaged probability; its table row is the mean of the seeds' own scores
preds["gru"] = rnn_p["gru"].values

y = preds["spike"].to_numpy()
week = ((preds["timestamp"] - preds["timestamp"].min()).dt.days // 7).to_numpy()
weeks = np.unique(week)
rows_of_week = {w: np.flatnonzero(week == w) for w in weeks}
rng = np.random.default_rng(0)
samples = []
for _ in range(N_BOOT):
    idx = np.concatenate([rows_of_week[w] for w in rng.choice(weeks, size=len(weeks), replace=True)])
    if y[idx].sum() > 0:
        samples.append(idx)

rf = preds["random_forest"].to_numpy()
gap, low, high, call = [], [], [], []
for name in table["model"]:
    if name == "random_forest" or name == "never_spike":
        gap.append(np.nan); low.append(np.nan); high.append(np.nan)
        call.append("reference" if name == "random_forest" else "")
        continue
    p = preds[name].to_numpy()
    point = average_precision_score(y, rf) - average_precision_score(y, p)
    boot = [average_precision_score(y[i], rf[i]) - average_precision_score(y[i], p[i]) for i in samples]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    gap.append(round(point, 4)); low.append(round(lo, 4)); high.append(round(hi, 4))
    if lo <= 0 <= hi:
        call.append("too small to call")
    else:
        call.append("forest better" if point > 0 else "forest worse")

table["forest_minus_model"] = gap
table["gap_95_low"] = low
table["gap_95_high"] = high
table["vs_forest"] = call
table = table.sort_values("test_pr_auc", ascending=False).reset_index(drop=True)

pd.set_option("display.width", 200)
print(f"Test hours: {len(y)}, spike hours: {int(y.sum())}, week-block resamples: {len(samples)}")
print(table.to_string(index=False))
table.to_csv(f"{RUN}/results_table.csv", index=False)
print(f"\nSaved {RUN}/results_table.csv")
