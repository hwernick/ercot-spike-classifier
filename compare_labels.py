# Side-by-side comparison of the $100 label and the scarcity-hour label (price above 18 x the previous trading day's
# Henry Hub gas price). Both labels are built on exactly the same hours, so the differences come from the label alone.
#
# Run after the full pipeline for both labels (results_table.py 100 and results_table.py scarcity):
#   python compare_labels.py
#
# Writes to data/processed/label_comparison/:
#   label_counts.csv      spike hours and base rate per split, for each label, and how many hours they share
#   label_by_year.csv     the same by year
#   extreme_gas_days.csv  days when gas was so expensive that the scarcity line rose above $180/MWh, so some
#                         $100 spikes don't count as scarcity hours
#   results.csv           every model's test PR-AUC under each label, next to that label's base rate. PR-AUC depends
#                         on how common the label is, so "lift" (PR-AUC / base rate) is the fairer number to compare.

import os
import numpy as np
import pandas as pd
from run_config import parse_run, HEAT_RATE

OLD = parse_run(["", "100"])["run"]
NEW = parse_run(["", "scarcity"])["run"]
OUT = "data/processed/label_comparison"
HOURLY = "data/processed/houston_hourly_full.csv"
EXTREME_LINE = 180   # $/MWh: a scarcity line this high means gas above $10/MMBtu
os.makedirs(OUT, exist_ok=True)

old = pd.read_csv(f"{OLD}/model_table.csv", parse_dates=["timestamp"], usecols=["timestamp", "split", "spike"])
new = pd.read_csv(f"{NEW}/model_table.csv", parse_dates=["timestamp"],
                  usecols=["timestamp", "split", "spike", "gas_price"])
assert (old["timestamp"].values == new["timestamp"].values).all(), "the two labels must cover the same hours"
assert (old["split"].values == new["split"].values).all()

hours = pd.DataFrame({"timestamp": old["timestamp"], "split": old["split"],
                      "spike_100": old["spike"].astype(int), "scarcity": new["spike"].astype(int),
                      "gas_price": new["gas_price"]})
price = pd.read_csv(HOURLY, parse_dates=["timestamp"])
price = price[~price["second_pass"]].set_index("timestamp")["houston_price"]
hours["price"] = hours["timestamp"].map(price)
hours["line"] = HEAT_RATE * hours["gas_price"]
hours["year"] = hours["timestamp"].dt.year


def counts(g):
    return pd.Series({
        "hours": len(g),
        "spike_100_hours": g["spike_100"].sum(),
        "spike_100_rate": round(g["spike_100"].mean(), 4),
        "scarcity_hours": g["scarcity"].sum(),
        "scarcity_rate": round(g["scarcity"].mean(), 4),
        "both": int(((g["spike_100"] == 1) & (g["scarcity"] == 1)).sum()),
        "only_100": int(((g["spike_100"] == 1) & (g["scarcity"] == 0)).sum()),
        "only_scarcity": int(((g["spike_100"] == 0) & (g["scarcity"] == 1)).sum()),
        "mean_scarcity_line": round(g["line"].mean(), 1),
    })


by_split = hours.groupby("split").apply(counts).loc[["train", "test"]]
by_year = hours.groupby("year").apply(counts)
by_split.to_csv(f"{OUT}/label_counts.csv")
by_year.to_csv(f"{OUT}/label_by_year.csv")
pd.set_option("display.width", 200)
print("Spike hours by split:")
print(by_split.to_string())
print("\nBy year:")
print(by_year.to_string())

day = hours.assign(date=(hours["timestamp"] - pd.Timedelta(hours=1)).dt.normalize())
extreme = (day[day["line"] >= EXTREME_LINE]
           .groupby("date")
           .agg(gas_price=("gas_price", "first"), scarcity_line=("line", "first"),
                max_price=("price", "max"), hours_above_100=("spike_100", "sum"),
                scarcity_hours=("scarcity", "sum"), split=("split", "first"))
           .round(2))
extreme.to_csv(f"{OUT}/extreme_gas_days.csv")
print(f"\nDays with a scarcity line of ${EXTREME_LINE}/MWh or more ({len(extreme)} days):")
print(extreme.to_string())

res = []
for label, run, rate_col in [("spike_100", OLD, "spike_100_rate"), ("scarcity", NEW, "scarcity_rate")]:
    t = pd.read_csv(f"{run}/results_table.csv")
    base_rate = by_split.loc["test", rate_col]
    t = t[["model", "cv_pr_auc", "test_pr_auc", "test_pr_auc_seed_sd", "test_f1", "test_precision",
           "test_recall", "vs_forest"]].copy()
    t.insert(0, "label", label)
    t["test_base_rate"] = base_rate
    t["lift"] = (t["test_pr_auc"] / base_rate).round(1)
    res.append(t)
res = pd.concat(res, ignore_index=True)
# The model mixture's name carries its weight, which differs by label, so line the rows up by the plain name.
res["model_name"] = res["model"].str.replace(r" \(w=.*\)", "", regex=True)
wide = res.pivot(index="model_name", columns="label", values=["test_pr_auc", "lift"])
wide.columns = [f"{a}_{b}" for a, b in wide.columns]
wide = wide.sort_values("test_pr_auc_scarcity", ascending=False)
res.to_csv(f"{OUT}/results.csv", index=False)
wide.to_csv(f"{OUT}/results_wide.csv")
print("\nTest PR-AUC and lift (PR-AUC / test base rate) under each label:")
print(wide.to_string())
