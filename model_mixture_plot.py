import os
import pandas as pd
import matplotlib.pyplot as plt
from run_config import parse_run

RUN = parse_run()["run"]   # "100" (default), another $ threshold, or "scarcity"
OUT = f"{RUN}/slides/6_model_mixture.png"
os.makedirs(f"{RUN}/slides", exist_ok=True)

weights = pd.read_csv(f"{RUN}/mixture_weights.csv")
comp = pd.read_csv(f"{RUN}/model_mixture_comparison.csv")
best = weights.loc[weights["training_cv_pr_auc"].idxmax()]
w = best["weight_on_forest"]

def test_score(name):
    return comp.loc[comp["model"] == name, "test_pr_auc"].iloc[0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8),
                               gridspec_kw={"width_ratios": [1.3, 1]})

# Left: how the weight was chosen (training years only)
ax1.plot(weights["weight_on_forest"], weights["training_cv_pr_auc"],
         marker="o", color="#2E7D5B")
ax1.scatter([w], [best["training_cv_pr_auc"]], s=120, color="#B0523B", zorder=3)
ax1.annotate(f"chosen: {w:.1f}", (w, best["training_cv_pr_auc"]),
             textcoords="offset points", xytext=(-20, -22))
ax1.set_xlabel("Weight on random forest (rest on boosting)")
ax1.set_ylabel("Training CV PR-AUC")
ax1.set_title("1. Choose the weight on training data")

# Right: compare on held-out test years
values = [test_score("random_forest"), test_score("boosting"),
          comp.loc[comp["model"].str.startswith("model mixture"), "test_pr_auc"].iloc[0]]
labels = ["Random forest", "Boosting", f"Model mixture (w={w:.1f})"]
bars = ax2.bar(labels, values, color=["#2E7D5B", "#B0523B", "#D9A441"], width=0.6)
for b, v in zip(bars, values):
    ax2.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center")
ax2.set_ylim(0, 0.7)
ax2.set_ylabel("Test PR-AUC (2024–2026)")
ax2.set_title("2. Compare on held-out test years")

for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Mixing the forest with boosting didn't beat the forest alone", fontsize=13)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print("Saved", OUT)