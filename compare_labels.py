# Side-by-side comparison of the three spike labels, all built on exactly the same hours, so the differences come
# from the label alone:
#   spike_100          price above $100/MWh
#   scarcity_nofloor   price above 18 x the previous trading day's Henry Hub gas price
#   scarcity           price above both 18 x gas and $100 (the default scarcity label)
#
# Run after the full pipeline for all three (results_table.py 100, scarcity_nofloor and scarcity):
#   python compare_labels.py
#
# Writes to data/processed/label_comparison/:
#   label_counts.csv      spike hours and base rate per split for each label, and how many hours each scarcity
#                         label shares with the $100 label
#   label_by_year.csv     the same by year
#   extreme_gas_days.csv  days when gas was so expensive that 18 x gas rose above $180/MWh, so some $100 spikes
#                         don't count as scarcity hours
#   results.csv           every model's test PR-AUC under each label, next to that label's base rate. PR-AUC depends
#                         on how common the label is, so "lift" (PR-AUC / base rate) is the fairer number to compare.

import os
import numpy as np
import pandas as pd
from run_config import parse_run, HEAT_RATE

LABELS = {"spike_100": "100", "scarcity_nofloor": "scarcity_nofloor", "scarcity": "scarcity"}
RUNS = {name: parse_run(["", arg])["run"] for name, arg in LABELS.items()}
OUT = "data/processed/label_comparison"
HOURLY = "data/processed/houston_hourly_full.csv"
EXTREME_LINE = 180   # $/MWh: 18 x gas this high means gas above $10/MMBtu
os.makedirs(OUT, exist_ok=True)

tables = {name: pd.read_csv(f"{run}/model_table.csv", parse_dates=["timestamp"]) for name, run in RUNS.items()}
base = tables["spike_100"]
for name, t in tables.items():
    assert (t["timestamp"].values == base["timestamp"].values).all(), "the labels must cover the same hours"
    assert (t["split"].values == base["split"].values).all()

hours = pd.DataFrame({"timestamp": base["timestamp"], "split": base["split"],
                      "gas_price": tables["scarcity"]["gas_price"]})
for name, t in tables.items():
    hours[name] = t["spike"].astype(int).values
price = pd.read_csv(HOURLY, parse_dates=["timestamp"])
price = price[~price["second_pass"]].set_index("timestamp")["houston_price"]
hours["price"] = hours["timestamp"].map(price)
hours["gas_line"] = HEAT_RATE * hours["gas_price"]
hours["year"] = hours["timestamp"].dt.year


def counts(g):
    row = {"hours": len(g)}
    for name in LABELS:
        row[f"{name}_hours"] = g[name].sum()
        row[f"{name}_rate"] = round(g[name].mean(), 4)
    for name in ["scarcity_nofloor", "scarcity"]:
        row[f"{name}_and_100"] = int(((g[name] == 1) & (g["spike_100"] == 1)).sum())
        row[f"{name}_not_100"] = int(((g[name] == 1) & (g["spike_100"] == 0)).sum())
        row[f"100_not_{name}"] = int(((g[name] == 0) & (g["spike_100"] == 1)).sum())
    row["mean_gas_line"] = round(g["gas_line"].mean(), 1)
    return pd.Series(row)


by_split = hours.groupby("split").apply(counts).loc[["train", "test"]]
by_year = hours.groupby("year").apply(counts)
by_split.to_csv(f"{OUT}/label_counts.csv")
by_year.to_csv(f"{OUT}/label_by_year.csv")
pd.set_option("display.width", 250)
print("Spike hours by split:")
print(by_split.T.to_string())
print("\nSpike hours by year:")
print(by_year[[f"{n}_hours" for n in LABELS] + ["mean_gas_line"]].to_string())

day = hours.assign(date=(hours["timestamp"] - pd.Timedelta(hours=1)).dt.normalize())
extreme = (day[day["gas_line"] >= EXTREME_LINE]
           .groupby("date")
           .agg(gas_price=("gas_price", "first"), gas_line=("gas_line", "first"),
                max_price=("price", "max"), hours_above_100=("spike_100", "sum"),
                scarcity_hours=("scarcity", "sum"), split=("split", "first"))
           .round(2))
extreme.to_csv(f"{OUT}/extreme_gas_days.csv")
print(f"\nDays with 18 x gas at ${EXTREME_LINE}/MWh or more ({len(extreme)} days):")
print(extreme.to_string())

res = []
for name, run in RUNS.items():
    t = pd.read_csv(f"{run}/results_table.csv")
    base_rate = by_split.loc["test", f"{name}_rate"]
    t = t[["model", "cv_pr_auc", "test_pr_auc", "test_pr_auc_seed_sd", "test_f1", "test_precision",
           "test_recall", "vs_forest"]].copy()
    t.insert(0, "label", name)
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
