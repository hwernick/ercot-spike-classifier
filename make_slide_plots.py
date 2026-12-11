import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

from run_config import parse_run, scarcity_line, SCARCITY, HEAT_RATE
CFG = parse_run()          # "100" (default), another $ threshold, or "scarcity"
THRESHOLD = CFG["threshold"]
RUN = CFG["run"]
MODEL_TABLE = f"{RUN}/model_table.csv"
PREDS = f"{RUN}/test_predictions.csv"
OUT_DIR = f"{RUN}/slides"
os.makedirs(OUT_DIR, exist_ok=True)

NAMES = ["never_spike", "persistence", "logistic", "random_forest", "boosting"]
COLORS = {"never_spike": "#888888", "persistence": "#E0A030", "logistic": "#7A9CC6",
          "random_forest": "#2E7D5B", "boosting": "#B0523B"}
LABELS = {"never_spike": "Never spike", "persistence": "Last hour's spike",
          "logistic": "Logistic regression", "random_forest": "Random forest",
          "boosting": "Boosting"}
GROUPS = {
    "Price history": ["price_lag1", "price_lag2", "price_lag3", "price_lag24", "price_lag168",
                      "price_mean_24h", "price_max_24h"],
    "Load": ["load_lag1", "load_lag24"],
    "Net load, wind, solar": ["net_load_lag1", "net_load_lag24", "wind_lag1", "solar_lag1"],
    "Calendar": ["hour_sin", "hour_cos", "day_of_week", "is_weekend", "month_sin", "month_cos"],
}
if CFG["label"] == SCARCITY:
    GROUPS["Gas price"] = ["gas_price"]

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_csv(MODEL_TABLE, parse_dates=["timestamp"])
preds = pd.read_csv(PREDS)
features = [c for c in df.columns if c not in ("timestamp", "spike", "split")]
test_df = df[df["split"] == "test"]

# 1. Spike rate by year
by_year = df.groupby(df["timestamp"].dt.year)["spike"].mean() * 100
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(by_year.index, by_year.values,
       color=["#2E7D5B" if y <= 2023 else "#B0523B" for y in by_year.index])
ax.set_xticks(by_year.index)
ax.set_xticklabels([str(y) if y < 2026 else "2026*" for y in by_year.index])
scarcity_name = f"{HEAT_RATE} x gas" + (f" and ${CFG['floor']}" if CFG.get("floor") else " price")
ax.set_ylabel(f"Hours above {scarcity_name} (%)" if CFG["label"] == SCARCITY
              else f"Hours above ${THRESHOLD:,.0f}/MWh (%)")
ax.set_title("Price spikes by year in Houston")
fig.text(0.01, 0.01, "Green = training years, red = test years. *2026 runs through October 24.",
         fontsize=8, color="#555555")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{OUT_DIR}/1_spikes_by_year.png", dpi=200)
plt.close(fig)

# 2. Model comparison on test years
y = preds["spike"]
prevalence = y.mean()
scores = [average_precision_score(y, preds[n]) for n in NAMES]
short_labels = {"never_spike": "Never\nspike", "persistence": "Last hour's\nspike",
                "logistic": "Logistic\nregression", "random_forest": "Random\nforest",
                "boosting": "Boosting"}
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar([short_labels[n] for n in NAMES], scores,
              color=[COLORS[n] for n in NAMES], width=0.6)
for b, s in zip(bars, scores):
    ax.text(b.get_x() + b.get_width() / 2, s + 0.01, f"{s:.2f}", ha="center", fontsize=11)
ax.axhline(prevalence, color="black", linestyle="--", linewidth=1,
           label=f"Spike rate in test years ({prevalence:.1%})")
ax.set_ylabel("Test PR-AUC (higher is better)")
ax.set_title("Model comparison on the 2024–2026 test years", pad=12)
ax.set_ylim(0, max(scores) + 0.12)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/2_model_comparison.png", dpi=200)
plt.close(fig)

# 3. Precision-recall curves
fig, ax = plt.subplots(figsize=(7, 5))
for n in NAMES[1:]:
    p, r, _ = precision_recall_curve(y, preds[n])
    ax.plot(r, p, color=COLORS[n], label=f"{LABELS[n]} ({average_precision_score(y, preds[n]):.2f})")
ax.axhline(prevalence, color="black", linestyle="--", linewidth=1, label="Never spike")
ax.set_xlabel("Recall (share of spikes caught)")
ax.set_ylabel("Precision (share of flagged hours that were spikes)")
ax.set_title("Precision vs. recall on the test years")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/3_precision_recall.png", dpi=200)
plt.close(fig)

# 4. Spike after a spike
line = scarcity_line(test_df["gas_price"], CFG["floor"]) if CFG["label"] == SCARCITY else THRESHOLD
hot = test_df[test_df["price_lag1"] > line]
cold = test_df[test_df["price_lag1"] <= line]
rates = [hot["spike"].mean(), cold["spike"].mean(), test_df["spike"].mean()]
counts = [len(hot), len(cold), len(test_df)]
labels = ["After a spike hour", "After a non-spike hour", "All test hours"]
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(labels, [r * 100 for r in rates], color=["#B0523B", "#7A9CC6", "#888888"])
for b, r, c in zip(bars, rates, counts):
    ax.text(b.get_x() + b.get_width() / 2, r * 100 + 0.8, f"{r:.0%}\n(n={c:,})", ha="center")
ax.set_ylabel("Chance the next hour is a spike (%)")
ax.set_title("Spikes cluster: a spike is far more likely after a spike")
ax.set_ylim(0, max(rates) * 100 + 10)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/4_spikes_cluster.png", dpi=200)
plt.close(fig)

# 5. Feature-group importance (refits the random forest, about a minute)
X_tr = df[df["split"] == "train"][features]
y_tr = df[df["split"] == "train"]["spike"].astype(int)
X_te, y_te = test_df[features], test_df["spike"].astype(int)
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=0)
rf.fit(X_tr, y_tr)
base = average_precision_score(y_te, rf.predict_proba(X_te)[:, 1])

def group_drop(cols, n_repeats=5):
    rng = np.random.default_rng(0)
    drops = []
    for _ in range(n_repeats):
        Xs = X_te.copy()
        order = rng.permutation(len(Xs))
        Xs[cols] = X_te[cols].values[order]
        drops.append(base - average_precision_score(y_te, rf.predict_proba(Xs)[:, 1]))
    return np.mean(drops)

drops = pd.Series({g: group_drop(c) for g, c in GROUPS.items()}).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(drops.index, drops.values, color="#2E7D5B")
for i, v in enumerate(drops.values):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center")
ax.set_xlabel("Drop in test PR-AUC when the group is shuffled")
ax.set_title("What the random forest relies on")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/5_feature_groups.png", dpi=200)
plt.close(fig)

print("Saved 5 plots to", OUT_DIR)