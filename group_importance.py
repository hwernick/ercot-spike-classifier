# Shuffle groups of correlated features Importance measures how much the trained forest’s accuracy drops when a feature’s
# values are scrambled across the test hours, so the link to the actual outcome is broken. A big drop means the model
# relied on that feature, and a small drop means it didn’t.


import numpy as np
import pandas as pd
import os
import sys
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

from run_config import parse_run
RUN = parse_run()["run"]   # "100" (default), another $ threshold, or "scarcity"
MODEL_TABLE = f"{RUN}/model_table.csv"
PREDS = f"{RUN}/test_predictions.csv"
PLOT = f"{RUN}/pr_curves.png"

# Feature groups: each group is shuffled as a unit
GROUPS = {
    "price history": ["price_lag1", "price_lag2", "price_lag3", "price_lag24", "price_lag168",
                      "price_mean_24h", "price_max_24h"],
    "load": ["load_lag1", "load_lag24"],
    "net load, wind, solar": ["net_load_lag1", "net_load_lag24", "wind_lag1", "solar_lag1"],
    "calendar": ["hour_sin", "hour_cos", "day_of_week", "is_weekend", "month_sin", "month_cos"],
    "gas price": ["gas_price"],   # scarcity runs only
}

df = pd.read_csv(MODEL_TABLE, parse_dates=["timestamp"])
features = [c for c in df.columns if c not in ("timestamp", "spike", "split")]
GROUPS = {g: cols for g, cols in GROUPS.items() if set(cols) <= set(features)}

# Make sure every feature belongs to exactly one group
grouped = [c for cols in GROUPS.values() for c in cols]
print("features not in any group:", sorted(set(features) - set(grouped)))

train = df[df["split"] == "train"]
test = df[df["split"] == "test"]
X_tr, y_tr = train[features], train["spike"].astype(int)
X_te, y_te = test[features], test["spike"].astype(int)

# Refit the random forest with the same settings as train_models.py
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=0)
rf.fit(X_tr, y_tr)
base = average_precision_score(y_te, rf.predict_proba(X_te)[:, 1])
print(f"\nRandom forest test PR-AUC (no shuffling): {base:.4f}")


def group_drop(cols, n_repeats=5):
    rng = np.random.default_rng(0)
    drops = []
    for _ in range(n_repeats):
        Xs = X_te.copy()
        order = rng.permutation(len(Xs))
        Xs[cols] = X_te[cols].values[order]  # same shuffle applied to every column in the group
        drops.append(base - average_precision_score(y_te, rf.predict_proba(Xs)[:, 1]))
    return np.mean(drops), np.std(drops)


print("\nDrop in test PR-AUC when a whole group is shuffled:")
for name, cols in GROUPS.items():
    mean, sd = group_drop(cols)
    print(f"  {name:24s} {mean:.4f}  (+/- {sd:.4f})")

# Precision-recall curves on the test years, for the slides
preds = pd.read_csv(PREDS)
prevalence = preds["spike"].mean()
fig, ax = plt.subplots(figsize=(7, 5))
for name in ["persistence", "logistic", "random_forest", "boosting"]:
    p, r, _ = precision_recall_curve(preds["spike"], preds[name])
    ap = average_precision_score(preds["spike"], preds[name])
    ax.plot(r, p, label=f"{name} (PR-AUC {ap:.2f})")
ax.axhline(prevalence, color="gray", linestyle="--", label=f"never spike ({prevalence:.3f})")
ax.set_xlabel("Recall (share of spikes caught)")
ax.set_ylabel("Precision (share of flagged hours that were spikes)")
ax.set_title("Houston spike prediction, 2024-2026 test years")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(PLOT, dpi=150)
print(f"\nSaved plot to {PLOT}")