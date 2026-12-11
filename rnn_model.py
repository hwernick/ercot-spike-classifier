# Recurrent network (GRU) for the same spike question, as Professor Vilalta suggested: the data is a time series, so
# compare a model built for sequences against the standard ML models in train_models.py.
#
# For each hour in model_table.csv the GRU reads the 168 hours before it (one week) of price, coast load, net load,
# wind and solar, and then adds the calendar terms of the hour being predicted, which are known in advance. It never
# sees the hour it predicts. It is scored on exactly the same hours, label, train/test split, time-ordered CV folds,
# cutoff rule and metrics as the other models, so its row lines up with model_results.csv.
#
# For scarcity runs (python rnn_model.py scarcity) the previous trading day's gas price is also known in advance, so it
# goes in next to the calendar terms.
#
# Run after build_model_table.py:  python rnn_model.py [threshold | scarcity]   (default 100)

import os
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             f1_score, precision_score, recall_score)

from run_config import parse_run
RUN = parse_run()["run"]   # "100" (default), another $ threshold, or "scarcity"
HOURLY = "data/processed/houston_hourly_full.csv"
MODEL_TABLE = f"{RUN}/model_table.csv"
START = "2019-01-01"   # same start as build_model_table.py

WINDOW = 168           # hours of history per prediction (one week, the longest lag in the feature table)
HIDDEN = 32
EPOCHS = 25            # upper limit; early stopping usually ends sooner
PATIENCE = 4
BATCH = 256
LR = 1e-3
SEEDS = [0, 1, 2]
SERIES = ["price", "coast_load", "net_load", "wind_mw", "solar_mw"]
CALENDAR = ["hour_sin", "hour_cos", "day_of_week", "is_weekend", "month_sin", "month_cos"]

torch.set_num_threads(os.cpu_count() or 4)


def best_cutoff(y, p):
    """Same rule as train_models.py: the cutoff with the best F1 on training CV predictions."""
    grid = np.linspace(0.005, 0.5, 100)
    f1s = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return grid[int(np.argmax(f1s))]


# ---- Hourly series on the same clock as build_model_table.py -------------------------------------------------------
raw = pd.read_csv(HOURLY, parse_dates=["timestamp"])
raw = raw[(raw["timestamp"] >= START) & (~raw["second_pass"])].drop(columns="second_pass")
raw = raw.set_index("timestamp").sort_index()
raw = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="h"))
hourly = pd.DataFrame(index=raw.index)
# Prices run from below zero to thousands of $/MWh, so compress them with a signed log before scaling
hourly["price"] = np.sign(raw["houston_price"]) * np.log1p(raw["houston_price"].abs())
hourly["coast_load"] = raw["coast_load"]
hourly["net_load"] = raw["coast_load"] - raw["wind_mw"] - raw["solar_mw"]
hourly["wind_mw"] = raw["wind_mw"]
hourly["solar_mw"] = raw["solar_mw"]
# Fill gaps with the last known value. This only carries the past forward, so it can't leak the future.
hourly = hourly.ffill()
series = hourly[SERIES].to_numpy(dtype=np.float32)
pos_of = pd.Series(np.arange(len(hourly)), index=hourly.index)

# ---- Same rows, label and split as the other models -----------------------------------------------------------------
table = pd.read_csv(MODEL_TABLE, parse_dates=["timestamp"])
table = table[table["timestamp"].map(pos_of).ge(WINDOW)]   # every row needs a full week of history
dropped = len(pd.read_csv(MODEL_TABLE, usecols=["timestamp"])) - len(table)
assert dropped == 0, f"{dropped} rows lack {WINDOW} hours of history; the GRU would not score the same hours"
# Inputs known before the hour starts: calendar terms, plus the gas price for scarcity runs
KNOWN = CALENDAR + [c for c in ["gas_price"] if c in table.columns]
train = table[table["split"] == "train"].reset_index(drop=True)
test = table[table["split"] == "test"].reset_index(drop=True)
pos_tr = train["timestamp"].map(pos_of).to_numpy()
pos_te = test["timestamp"].map(pos_of).to_numpy()
cal_tr = train[KNOWN].to_numpy(dtype=np.float32)
cal_te = test[KNOWN].to_numpy(dtype=np.float32)
y_tr = train["spike"].astype(int).to_numpy()
y_te = test["spike"].astype(int).to_numpy()
print(f"train: {len(train)} hours, test: {len(test)} hours, test spikes: {y_te.sum()}")

OFFSETS = np.arange(-WINDOW, 0)   # hours t-168 ... t-1; the hour being predicted (t) is never included


def windows(pos, scaled):
    x = scaled[pos[:, None] + OFFSETS[None, :]]
    return np.nan_to_num(x, nan=0.0)   # a gap before any data exists becomes the training mean


class SpikeGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(len(SERIES), HIDDEN, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HIDDEN + len(KNOWN), 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, cal):
        _, h = self.gru(seq)
        return self.head(torch.cat([h[-1], cal], dim=1)).squeeze(1)


def scaler(pos_fit):
    """Means and spreads from training hours only (every hour up to the last training row)."""
    past = series[: pos_fit.max()]
    mu, sd = np.nanmean(past, axis=0), np.nanstd(past, axis=0) + 1e-6
    cal_mu, cal_sd = cal_tr.mean(axis=0), cal_tr.std(axis=0) + 1e-6
    return (series - mu) / sd, cal_mu, cal_sd


def predict(model, pos, cal, scaled, cal_mu, cal_sd):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(pos), 2048):
            seq = torch.from_numpy(windows(pos[i:i + 2048], scaled))
            c = torch.from_numpy((cal[i:i + 2048] - cal_mu) / cal_sd)
            out.append(torch.sigmoid(model(seq, c)).numpy())
    return np.concatenate(out)


def fit(pos, cal, y, seed, epochs=None):
    """Train on the given hours. With epochs=None, hold out the last 15% of them (in time order) to stop early,
    and return the best epoch count. With a fixed epochs, train on all of them for that many epochs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scaled, cal_mu, cal_sd = scaler(pos)
    if epochs is None:
        cut = int(len(pos) * 0.85)
        fit_idx, stop_idx = np.arange(cut), np.arange(cut, len(pos))
    else:
        fit_idx, stop_idx = np.arange(len(pos)), None
    model = SpikeGRU()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_epoch, best_state, bad = -1.0, 0, None, 0
    for epoch in range(1, (epochs or EPOCHS) + 1):
        model.train()
        order = rng.permutation(fit_idx)
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            seq = torch.from_numpy(windows(pos[b], scaled))
            c = torch.from_numpy((cal[b] - cal_mu) / cal_sd)
            opt.zero_grad()
            loss = loss_fn(model(seq, c), torch.from_numpy(y[b].astype(np.float32)))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if stop_idx is None:
            continue
        score = average_precision_score(y[stop_idx], predict(model, pos[stop_idx], cal[stop_idx],
                                                             scaled, cal_mu, cal_sd))
        if score > best:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, (scaled, cal_mu, cal_sd), best_epoch


tscv = TimeSeriesSplit(n_splits=5)   # same folds as train_models.py
seed_rows, seed_preds, fold_rows = [], [], []
for seed in SEEDS:
    oof_p, oof_y, cv_pr, best_epochs = [], [], [], []
    for k, (tr_idx, va_idx) in enumerate(tscv.split(pos_tr), 1):
        model, (scaled, cal_mu, cal_sd), ep = fit(pos_tr[tr_idx], cal_tr[tr_idx], y_tr[tr_idx], seed)
        p = predict(model, pos_tr[va_idx], cal_tr[va_idx], scaled, cal_mu, cal_sd)
        oof_p.append(p)
        oof_y.append(y_tr[va_idx])
        cv_pr.append(average_precision_score(y_tr[va_idx], p))
        best_epochs.append(ep)
        fold_rows.append({"seed": seed, "fold": k, "pr_auc": cv_pr[-1], "epochs": ep})
    oof_p, oof_y = np.concatenate(oof_p), np.concatenate(oof_y)
    cutoff = best_cutoff(oof_y, oof_p)
    print(f"seed {seed}: CV PR-AUC mean {np.mean(cv_pr):.3f}, sd {np.std(cv_pr):.3f}, "
          f"folds {np.round(cv_pr, 3)}, best epochs {best_epochs}")

    # Refit on all training years for the typical number of epochs found in CV, then score the test years once
    n_epochs = int(np.median(best_epochs))
    model, (scaled, cal_mu, cal_sd), _ = fit(pos_tr, cal_tr, y_tr, seed, epochs=n_epochs)
    p_te = predict(model, pos_te, cal_te, scaled, cal_mu, cal_sd)
    pred = (p_te >= cutoff).astype(int)
    seed_rows.append({
        "seed": seed,
        "cv_pr_auc": np.mean(cv_pr),
        "cv_pr_auc_sd": np.std(cv_pr),
        "test_pr_auc": average_precision_score(y_te, p_te),
        "test_roc_auc": roc_auc_score(y_te, p_te),
        "test_brier": brier_score_loss(y_te, p_te),
        "cutoff": cutoff,
        "test_f1": f1_score(y_te, pred, zero_division=0),
        "test_precision": precision_score(y_te, pred, zero_division=0),
        "test_recall": recall_score(y_te, pred, zero_division=0),
        "hours_flagged": int(pred.sum()),
        "final_epochs": n_epochs,
    })
    seed_preds.append(p_te)
    print(f"seed {seed}: test PR-AUC {seed_rows[-1]['test_pr_auc']:.3f}")

seeds = pd.DataFrame(seed_rows)
print("\nGRU by seed:")
print(seeds.round(4).to_string(index=False))

# One row in the same format as model_results.csv: the mean over seeds, plus how much it moved between seeds
summary = {"model": "gru"}
for col in ["cv_pr_auc", "test_pr_auc", "test_roc_auc", "test_brier", "cutoff",
            "test_f1", "test_precision", "test_recall"]:
    summary[col] = round(seeds[col].mean(), 4)
summary["hours_flagged"] = int(round(seeds["hours_flagged"].mean()))
summary["cv_pr_auc_sd"] = round(seeds["cv_pr_auc_sd"].mean(), 4)
summary["test_pr_auc_seed_sd"] = round(seeds["test_pr_auc"].std(ddof=0), 4)
print("\nGRU summary (mean of seeds):")
print(pd.Series(summary).to_string())

preds = pd.DataFrame({"timestamp": test["timestamp"], "spike": y_te})
for seed, p in zip(SEEDS, seed_preds):
    preds[f"gru_seed{seed}"] = p
preds["gru"] = np.mean(seed_preds, axis=0)   # seed-averaged probability, used for plots and the noise check
preds.to_csv(f"{RUN}/rnn_predictions.csv", index=False)
seeds.to_csv(f"{RUN}/rnn_by_seed.csv", index=False)
pd.DataFrame(fold_rows).to_csv(f"{RUN}/rnn_fold_scores.csv", index=False)
pd.DataFrame([summary]).to_csv(f"{RUN}/rnn_results.csv", index=False)
print(f"\nSaved to {RUN}/rnn_results.csv, rnn_by_seed.csv, rnn_fold_scores.csv, rnn_predictions.csv")
