# Builds one hourly table with the real-time price of every ERCOT load zone and the load of every weather zone, for
# the zones-as-tasks meta-learning experiment. It reads the same raw files as build_houston_hourly.py, but keeps every
# zone instead of only Houston, and only the years the models use (2018 on, so 2019 has a full week of lags).
#
#   python build_zone_hourly.py
#
# Reads   data/raw/*RTMLZHBSPP*.xlsx          ERCOT real-time load zone and hub prices, one file per year
#         data/raw/*load*.xls / *load*.xlsx   ERCOT native load by weather zone, one file per year
# Writes  data/processed/zones_hourly.csv.gz  one row per hour: price_<zone> for each load zone (LZ_HOUSTON,
#                                             LZ_NORTH, ...) and load_<weather zone> (COAST, NORTH, ...)
#
# The file is compressed so it fits through Google Drive's download limit. If data/processed/houston_hourly_full.csv
# is there, the script checks that its Houston column matches that file's prices exactly.

import glob
import os
import re
import numpy as np
import pandas as pd

RAW = "data/raw"
OUT = "data/processed/zones_hourly.csv.gz"
CHECK = "data/processed/houston_hourly_full.csv"
FIRST_YEAR = 2018
WEATHER_ZONES = ["COAST", "EAST", "FWEST", "NORTH", "NCENT", "SOUTH", "SCENT", "WEST", "ERCOT"]


def file_year(path):
    years = re.findall(r"(20\d\d)", os.path.basename(path))
    return int(years[-1]) if years else None


def parse_hour_ending(series):
    """Same as build_houston_hourly.py: hour-ending labels to timestamps; hour 24 is midnight at the end of the day."""
    s = series.astype(str).str.strip()
    is_iso = s.str.match(r"^\d{4}-")
    out = pd.Series(pd.NaT, index=series.index, dtype="object")
    out[is_iso] = pd.to_datetime(s[is_iso], errors="coerce").dt.round("h")
    us = s[~is_iso]
    date = pd.to_datetime(us.str[:10], format="%m/%d/%Y", errors="coerce")
    hour = pd.to_numeric(us.str[11:13], errors="coerce")
    out[~is_iso] = date + pd.to_timedelta(hour, unit="h")
    return pd.to_datetime(out)


def read_prices():
    paths = [p for p in sorted(glob.glob(f"{RAW}/*RTMLZHBSPP*.xlsx")) if (file_year(p) or 0) >= FIRST_YEAR]
    assert paths, f"no price files for {FIRST_YEAR} on in {RAW}"
    frames = []
    for path in paths:
        print("reading", os.path.basename(path), flush=True)
        for _, d in pd.read_excel(path, sheet_name=None).items():
            d = d.dropna(subset=["Delivery Interval", "Settlement Point Name"])
            d = d[d["Settlement Point Type"] == "LZ"]
            frames.append(d[["Delivery Date", "Delivery Hour", "Repeated Hour Flag", "Settlement Point Name",
                             "Settlement Point Price"]])
    p = pd.concat(frames, ignore_index=True)
    p["price"] = pd.to_numeric(p["Settlement Point Price"], errors="coerce")
    date = pd.to_datetime(p["Delivery Date"].astype(str).str[:10], format="%m/%d/%Y")
    hour = pd.to_numeric(p["Delivery Hour"], errors="coerce").astype(int)
    p["timestamp"] = date + pd.to_timedelta(hour, unit="h")
    p["second_pass"] = p["Repeated Hour Flag"].astype(str).str.strip().eq("Y")
    # Four 15-minute prices per hour, averaged, as in build_houston_hourly.py
    hourly = p.pivot_table(index=["timestamp", "second_pass"], columns="Settlement Point Name",
                           values="price", aggfunc="mean")
    hourly.columns = [f"price_{c}" for c in hourly.columns]
    return hourly.reset_index()


def read_load():
    paths = [p for p in sorted(glob.glob(f"{RAW}/*.xls*"))
             if "load" in os.path.basename(p).lower() and (file_year(p) or 0) >= FIRST_YEAR]
    assert paths, f"no load files for {FIRST_YEAR} on in {RAW}"
    frames = []
    for path in paths:
        print("reading", os.path.basename(path), flush=True)
        for _, d in pd.read_excel(path, sheet_name=None).items():
            time_col = [c for c in d.columns if "hour" in str(c).lower()][0]
            d = d.dropna(subset=[time_col, "COAST"])
            cols = {"timestamp": parse_hour_ending(d[time_col])}
            for z in WEATHER_ZONES:
                if z in d.columns:
                    cols[f"load_{z}"] = pd.to_numeric(d[z], errors="coerce")
            frames.append(pd.DataFrame(cols))
    load = pd.concat(frames, ignore_index=True).dropna(subset=["timestamp"])
    # The second occurrence of a repeated fall hour is the second row with that timestamp
    load["second_pass"] = load.groupby("timestamp").cumcount().gt(0)
    return load


prices = read_prices()
load = read_load()
merged = prices.merge(load, on=["timestamp", "second_pass"], how="inner").sort_values(["timestamp", "second_pass"])
merged = merged[merged["timestamp"] >= f"{FIRST_YEAR}-01-01"]

price_cols = [c for c in merged.columns if c.startswith("price_")]
load_cols = [c for c in merged.columns if c.startswith("load_")]
merged[price_cols] = merged[price_cols].round(2)
merged[load_cols] = merged[load_cols].round(1)

print(f"\nrows: {len(merged)}, from {merged['timestamp'].min()} to {merged['timestamp'].max()}")
print("load zones:", ", ".join(c[6:] for c in price_cols))
print("weather zones:", ", ".join(c[5:] for c in load_cols))
print("\nHours above $100 by zone and year:")
print((merged[price_cols] > 100).groupby(merged["timestamp"].dt.year).sum().to_string())
print("\nMissing values per column:")
print(merged[price_cols + load_cols].isna().sum().to_string())

if os.path.exists(CHECK) and "price_LZ_HOUSTON" in merged.columns:
    ref = pd.read_csv(CHECK, parse_dates=["timestamp"])[["timestamp", "second_pass", "houston_price"]]
    both = merged.merge(ref, on=["timestamp", "second_pass"])
    gap = np.abs(both["price_LZ_HOUSTON"] - both["houston_price"]).max()
    print(f"\nCheck against {CHECK}: {len(both)} shared hours, largest Houston price difference ${gap:.3f}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
merged.to_csv(OUT, index=False)
print(f"\nSaved to {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
