# "Model mixture": a weighted average of the random forest's and boosting's predicted probabilities, with the
# weight chosen on training CV only. Called a mixture rather than an "ensemble", because in ML "ensemble" usually
# means bagging or boosting (the forest and boosting are already ensembles of trees in that sense).

import numpy as np
import pandas as pd
import os
import sys
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
                             f1_score, precision_score, recall_score)

from run_config import parse_run
RUN = parse_run()["run"]   # "100" (default), another $ threshold, or "scarcity"
MODEL_TABLE = f"{RUN}/model_table.csv"
OUT = f"{RUN}/model_mixture_predictions.csv"


def make_models():
    return {
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                n_jobs=-1, random_state=0),
        "boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
    }


def best_cutoff(y, p):
    grid = np.linspace(0.005, 0.5, 100)
    f1s = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return grid[int(np.argmax(f1s))]


df = pd.read_csv(MODEL_TABLE, parse_dates=["timestamp"])
features = [c for c in df.columns if c not in ("timestamp", "spike", "split")]
train = df[df["split"] == "train"].reset_index(drop=True)
test = df[df["split"] == "test"].reset_index(drop=True)
X_tr, y_tr = train[features], train["spike"].astype(int)
X_te, y_te = test[features], test["spike"].astype(int)

# 1. Out-of-fold predictions on the training years (time-blocked CV)
# Fold 1: train on block 1, predict block 2.
# Fold 2: train on blocks 1–2, predict block 3.
# Fold 3: train on blocks 1–3, predict block 4.
# Fold 4: train on blocks 1–4, predict block 5.

tscv = TimeSeriesSplit(n_splits=5)
val_idx_all = []
oof = {"random_forest": [], "boosting": []}
folds = []  # one (actual, forest, boosting) tuple per fold, kept for the fold-spread check
for tr_idx, va_idx in tscv.split(X_tr):
    val_idx_all.append(va_idx)
    this_fold = {}
    for name, model in make_models().items():
        model.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        this_fold[name] = model.predict_proba(X_tr.iloc[va_idx])[:, 1]
        oof[name].append(this_fold[name])
    folds.append((y_tr.values[va_idx], this_fold["random_forest"], this_fold["boosting"]))

val_idx = np.concatenate(val_idx_all)
y_oof = y_tr.values[val_idx]
p_rf_oof = np.concatenate(oof["random_forest"])
p_gb_oof = np.concatenate(oof["boosting"])

# 2. Choose the mixture weight on training CV only
# try every combination of boosting & RF from 0 to 1

weights = np.round(np.arange(0, 1.01, 0.1), 2)
ap_by_w = {w: average_precision_score(y_oof, w * p_rf_oof + (1 - w) * p_gb_oof) for w in weights}
best_w = max(ap_by_w, key=ap_by_w.get)
print("Weight on random forest -> training CV PR-AUC")
for w in weights:
    print(f"  {w:.1f}  {ap_by_w[w]:.4f}")
print(f"Best weight on random forest: {best_w}")

# 2b. Fold-to-fold spread: score each training fold on its own, using the chosen weight
fold_rows = []
for i, (y_va, p_rf_va, p_gb_va) in enumerate(folds, 1):
    fold_rows.append({
        "fold": i,
        "random_forest": average_precision_score(y_va, p_rf_va),
        "boosting": average_precision_score(y_va, p_gb_va),
        "model_mixture": average_precision_score(y_va, best_w * p_rf_va + (1 - best_w) * p_gb_va),
    })
fold_df = pd.DataFrame(fold_rows)
print("\nTraining CV PR-AUC by fold (mean, sd across folds):")
for name in ["random_forest", "boosting", "model_mixture"]:
    s = fold_df[name].values
    print(f"  {name}: mean {np.mean(s):.3f}, sd {np.std(s):.3f}, folds {np.round(s, 3)}")
fold_df.to_csv(f"{RUN}/model_mixture_fold_scores.csv", index=False)

# 3. Refit both models on all training years and score the test years once
models = make_models()
for m in models.values():
    m.fit(X_tr, y_tr)
p_rf_te = models["random_forest"].predict_proba(X_te)[:, 1]
p_gb_te = models["boosting"].predict_proba(X_te)[:, 1]

mixture_name = f"model mixture (w={best_w})"
candidates = {
    "random_forest": (p_rf_oof, p_rf_te),
    "boosting": (p_gb_oof, p_gb_te),
    mixture_name: (best_w * p_rf_oof + (1 - best_w) * p_gb_oof,
                 best_w * p_rf_te + (1 - best_w) * p_gb_te),
}

# 4. Compare on the test years, each with a cutoff chosen on training CV
rows = []
for name, (po, pt) in candidates.items():
    cutoff = best_cutoff(y_oof, po)
    pred = (pt >= cutoff).astype(int)
    rows.append({
        "model": name,
        "test_pr_auc": round(average_precision_score(y_te, pt), 4),
        "test_roc_auc": round(roc_auc_score(y_te, pt), 4),
        "test_brier": round(brier_score_loss(y_te, pt), 4),
        "cutoff": round(cutoff, 3),
        "test_f1": round(f1_score(y_te, pred, zero_division=0), 3),
        "test_precision": round(precision_score(y_te, pred, zero_division=0), 3),
        "test_recall": round(recall_score(y_te, pred, zero_division=0), 3),
        "hours_flagged": int(pred.sum()),
    })

print("\nTest-year comparison:")
print(pd.DataFrame(rows).to_string(index=False))

pd.DataFrame({
    "timestamp": test["timestamp"], "spike": y_te,
    "random_forest": p_rf_te, "boosting": p_gb_te, "model_mixture": candidates[mixture_name][1],
}).to_csv(OUT, index=False)
print(f"\nSaved predictions to {OUT}")

pd.Series(ap_by_w, name="training_cv_pr_auc").rename_axis("weight_on_forest").to_csv(f"{RUN}/mixture_weights.csv")
pd.DataFrame(rows).to_csv(f"{RUN}/model_mixture_comparison.csv", index=False)