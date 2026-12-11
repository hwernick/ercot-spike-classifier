# It trains five models on 2019–2023, sets each spike cutoff using
# training data, then scores them once on 2024–2026.


import numpy as np
import pandas as pd
import numpy as np
import os
import sys
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             f1_score, precision_score, recall_score)

from run_config import parse_run, scarcity_line, SCARCITY, HEAT_RATE
CFG = parse_run()          # "100" (default), another $ threshold, or "scarcity"
THRESHOLD = CFG["threshold"]
RUN = CFG["run"]
IN = f"{RUN}/model_table.csv"
OUT = f"{RUN}/test_predictions.csv"


class NeverSpike:
    """Naive baseline: always predicts the training spike rate, and is never flagged as a spike."""
    def fit(self, X, y):
        self.rate = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.rate), np.full(len(X), self.rate)])


class Persistence:
    """Baseline: predicts a spike if the previous hour's price was above the spike line.
    $ threshold runs: score = price / 1000, so the line sits at threshold / 1000.
    Scarcity runs: score = (price / scarcity line) / 10, where the line is 18 x gas or the floor if higher,
    so the line sits at 0.1."""
    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        if CFG["label"] == SCARCITY:
            s = np.clip(X["price_lag1"].values / scarcity_line(X["gas_price"].values, CFG["floor"]) / 10, 0, 1)
        else:
            s = np.clip(X["price_lag1"].values / 1000, 0, 1)
        return np.column_stack([1 - s, s])


def best_cutoff(y, p):
    grid = np.linspace(0.005, 0.5, 100)
    f1s = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return grid[int(np.argmax(f1s))]


PERSISTENCE_LINE = 0.1 if CFG["label"] == SCARCITY else THRESHOLD / 1000
FIXED_CUTOFF = {"never_spike": 1.01, "persistence": PERSISTENCE_LINE - 1e-9}

df = pd.read_csv(IN, parse_dates=["timestamp"])
features = [c for c in df.columns if c not in ("timestamp", "spike", "split")]
train = df[df["split"] == "train"].reset_index(drop=True)
test = df[df["split"] == "test"].reset_index(drop=True)
X_tr, y_tr = train[features], train["spike"].astype(int)
X_te, y_te = test[features], test["spike"].astype(int)
print(f"train: {len(train)} hours, test: {len(test)} hours, test spikes: {y_te.sum()}")

models = {
    "never_spike": NeverSpike(),
    "persistence": Persistence(),
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                            n_jobs=-1, random_state=0),
    "boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
}

tscv = TimeSeriesSplit(n_splits=5)
rows = []
test_preds = pd.DataFrame({"timestamp": test["timestamp"], "spike": y_te})




# Where models actually get trained
for name, model in models.items():
    # Time-blocked CV on the training years: each fold trains on the past and tests on the next block
    oof_p, oof_y, cv_pr = [], [], []
    for tr_idx, va_idx in tscv.split(X_tr):
        model.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        p = model.predict_proba(X_tr.iloc[va_idx])[:, 1]
        oof_p.append(p)
        oof_y.append(y_tr.iloc[va_idx].values)
        cv_pr.append(average_precision_score(y_tr.iloc[va_idx], p))
    oof_p = np.concatenate(oof_p)
    oof_y = np.concatenate(oof_y)
    print(f"{name}: CV PR-AUC mean {np.mean(cv_pr):.3f}, sd {np.std(cv_pr):.3f}, folds {np.round(cv_pr, 3)}")

    # Cutoff chosen on training CV only, unless it is a fixed baseline rule
    cutoff = FIXED_CUTOFF[name] if name in FIXED_CUTOFF else best_cutoff(oof_y, oof_p)

    # Refit on all training years, then score the untouched test years once
    model.fit(X_tr, y_tr)
    p_te = model.predict_proba(X_te)[:, 1]
    pred = (p_te >= cutoff).astype(int)

    rows.append({
        "model": name,
        "cv_pr_auc": round(np.mean(cv_pr), 4),
        "cv_pr_auc_sd": round(np.std(cv_pr), 4),
        "test_pr_auc": round(average_precision_score(y_te, p_te), 4),
        "test_roc_auc": round(roc_auc_score(y_te, p_te), 4),
        "test_brier": round(brier_score_loss(y_te, p_te), 4),
        "cutoff": round(cutoff, 3),
        "test_f1": round(f1_score(y_te, pred, zero_division=0), 3),
        "test_precision": round(precision_score(y_te, pred, zero_division=0), 3),
        "test_recall": round(recall_score(y_te, pred, zero_division=0), 3),
        "hours_flagged": int(pred.sum()),
    })
    test_preds[name] = p_te

print("\nResults:")
print(pd.DataFrame(rows).to_string(index=False))
test_preds.to_csv(OUT, index=False)
print(f"\nSaved test predictions to {OUT}")

# Which features the random forest relies on: how much test PR-AUC drops when each feature is shuffled
rf = models["random_forest"]  # already fit on all training years above
imp = permutation_importance(rf, X_te, y_te, scoring="average_precision",
                             n_repeats=3, random_state=0, n_jobs=-1)
importance = pd.Series(imp.importances_mean, index=features).sort_values(ascending=False)
print("\nRandom forest permutation importance (drop in test PR-AUC when shuffled):")
print(importance.round(4).to_string())

pd.DataFrame(rows).to_csv(f"{RUN}/model_results.csv", index=False)