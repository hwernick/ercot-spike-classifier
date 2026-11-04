import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

THRESHOLDS = [100, 200, 1000]
MODELS = ["persistence", "random_forest", "boosting"]
LABELS = {"persistence": "Last hour's spike", "random_forest": "Random forest", "boosting": "Boosting"}
COLORS = {"persistence": "#E0A030", "random_forest": "#2E7D5B", "boosting": "#B0523B"}
OUT = "data/processed/threshold_sensitivity.png"

rows = []
for t in THRESHOLDS:
    p = pd.read_csv(f"data/processed/spike_{t}/test_predictions.csv")
    n_spikes = int(p["spike"].sum())
    for m in MODELS:
        rows.append({"threshold": t, "model": m, "pr_auc": average_precision_score(p["spike"], p[m]), "n_spikes": n_spikes})
res = pd.DataFrame(rows)
print(res.pivot(index="threshold", columns="model", values="pr_auc").round(3).to_string())

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(THRESHOLDS))
width = 0.25
for i, m in enumerate(MODELS):
    vals = res[res["model"] == m]["pr_auc"].values
    bars = ax.bar(x + (i - 1) * width, vals, width, color=COLORS[m], label=LABELS[m])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([f"> ${t:,}/MWh\n({res[res.threshold == t].n_spikes.iloc[0]} test spike hours)"
                    for t in THRESHOLDS])
ax.set_ylabel("Test PR-AUC (higher is better)")
ax.set_title(r"Same ranking at \$100 and \$200, noisier as spikes get rare")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("Saved", OUT)