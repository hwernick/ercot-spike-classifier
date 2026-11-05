# Builds a table with one row per hour of Houston data from 2019 onward, where each row holds features computed only
# from earlier hours (lagged prices, load, net load, wind and solar, plus calendar terms) and a label marking whether
# that hour’s price exceeded the threshold. It then splits the rows into training data (through 2023) and test data
# (2024 onward) and saves the result as model_table.csv.


import os
import sys
import numpy as np
import pandas as pd

IN = "data/processed/houston_hourly_full.csv"
THRESHOLD = float(sys.argv[1]) if len(sys.argv) > 1 else 100   # spike = price above this $/MWh
RUN = f"data/processed/spike_{int(THRESHOLD)}"
OUT = f"{RUN}/model_table.csv"
START = "2019-01-01"
TRAIN_END = "2023-12-31"
os.makedirs(RUN, exist_ok=True)

df = pd.read_csv(IN, parse_dates=["timestamp"])
df = df[(df["timestamp"] >= START) & (~df["second_pass"])]
df = df.drop(columns="second_pass").set_index("timestamp").sort_index()
# Put every hour on the clock so lags always mean "1 hour ago", "24 hours ago", etc.
df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
df.index.name = "timestamp"

df["net_load"] = df["coast_load"] - df["wind_mw"] - df["solar_mw"]

feat = pd.DataFrame(index=df.index)

# Past prices (all shifted so the current hour is never used)
for lag in [1, 2, 3, 24, 168]:
    feat[f"price_lag{lag}"] = df["houston_price"].shift(lag)
feat["price_mean_24h"] = df["houston_price"].shift(1).rolling(24).mean()
feat["price_max_24h"] = df["houston_price"].shift(1).rolling(24).max()

# Past load, net load, wind and solar
for lag in [1, 24]:
    feat[f"load_lag{lag}"] = df["coast_load"].shift(lag)
    feat[f"net_load_lag{lag}"] = df["net_load"].shift(lag)
feat["wind_lag1"] = df["wind_mw"].shift(1)
feat["solar_lag1"] = df["solar_mw"].shift(1)

# Calendar features (known in advance)
t = feat.index
feat["hour_sin"] = np.sin(2 * np.pi * t.hour / 24)
feat["hour_cos"] = np.cos(2 * np.pi * t.hour / 24)
feat["day_of_week"] = t.dayofweek
feat["is_weekend"] = (t.dayofweek >= 5).astype(int)
feat["month_sin"] = np.sin(2 * np.pi * t.month / 12)
feat["month_cos"] = np.cos(2 * np.pi * t.month / 12)

# Target: is this hour a spike?
feat["spike"] = (df["houston_price"] > THRESHOLD).astype(float).where(df["houston_price"].notna())

table = feat.dropna()
table["split"] = np.where(table.index <= pd.Timestamp(TRAIN_END), "train", "test")
table = table.reset_index()

features = [c for c in table.columns if c not in ("timestamp", "spike", "split")]
assert "houston_price" not in features  # guard against leaking the current price

table.to_csv(OUT, index=False)

print("rows:", len(table), " features:", len(features))
print("\nSpike rate by split:")
print(table.groupby("split")["spike"].agg(["count", "mean"]).round(4).to_string())
print("\nSpike hours by year:")
print(table.groupby(table["timestamp"].dt.year)["spike"].agg(["count", "sum"]).to_string())
print("\nFeatures:", features)
print(f"\nSaved to {OUT}")