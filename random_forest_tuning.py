import itertools
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import average_precision_score

from run_config import parse_run
RUN = parse_run()["run"]   # "100" (default), another $ threshold, or "scarcity"
MODEL_TABLE = f"{RUN}/model_table.csv"
OUT = f"{RUN}/rf_tuning.csv"

df = pd.read_csv(MODEL_TABLE, parse_dates=["timestamp"])
features = [c for c in df.columns if c not in ("timestamp", "spike", "split")]
train = df[df["split"] == "train"].reset_index(drop=True)
test = df[df["split"] == "test"].reset_index(drop=True)
X_tr, y_tr = train[features], train["spike"].astype(int)
X_te, y_te = test[features], test["spike"].astype(int)

grid = {
    "n_estimators": [100, 300],
    "min_samples_leaf": [5, 20, 50],
    "max_features": ["sqrt", 0.5],
}
combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
tscv = TimeSeriesSplit(n_splits=5)

rows = []
for params in combos:
    # Choose settings using only the training years (time-ordered folds)
    fold_scores = []
    for tr_idx, va_idx in tscv.split(X_tr):
        model = RandomForestClassifier(**params, n_jobs=-1, random_state=0)
        model.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        p = model.predict_proba(X_tr.iloc[va_idx])[:, 1]
        fold_scores.append(average_precision_score(y_tr.iloc[va_idx], p))
    # Shown for transparency only. Do not use it to choose settings.
    final = RandomForestClassifier(**params, n_jobs=-1, random_state=0).fit(X_tr, y_tr)
    test_pr = average_precision_score(y_te, final.predict_proba(X_te)[:, 1])
    rows.append({**params, "cv_pr_auc": round(np.mean(fold_scores), 4),
                 "test_pr_auc": round(test_pr, 4)})
    print(rows[-1])

res = pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False)
res.to_csv(OUT, index=False)
print("\nRanked by training CV PR-AUC (this is how settings are chosen):")
print(res.to_string(index=False))
best = res.iloc[0]
print(f"\nBest on training CV: n_estimators={best.n_estimators}, "
      f"min_samples_leaf={best.min_samples_leaf}, max_features={best.max_features}")
print(f"That combination's test PR-AUC: {best.test_pr_auc}")