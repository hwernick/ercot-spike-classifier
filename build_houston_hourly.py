# Reads the load files, lines up price and load hour by hour, and saves the merged table that everything
# downstream uses.


import glob
import os
import pandas as pd

RAW = "data/raw"
OUT = "data/processed/houston_hourly.csv"
ZONE = "LZ_HOUSTON"


def parse_hour_ending(series):
    """Turn hour-ending labels into real timestamps.
    Handles ISO datetimes (2011-2016) and 'MM/DD/YYYY HH:00' strings (2017+).
    Hour 24 means midnight at the end of that day."""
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
    frames = []
    for path in sorted(glob.glob(f"{RAW}/*RTMLZHBSPP*.xlsx")):
        for _, d in pd.read_excel(path, sheet_name=None).items():
            d = d.dropna(subset=["Delivery Interval", "Settlement Point Name"])
            d = d[(d["Settlement Point Name"] == ZONE) & (d["Settlement Point Type"] == "LZ")]
            frames.append(d)
    p = pd.concat(frames, ignore_index=True)
    p["price"] = pd.to_numeric(p["Settlement Point Price"], errors="coerce")
    date = pd.to_datetime(p["Delivery Date"].astype(str).str[:10], format="%m/%d/%Y")
    hour = pd.to_numeric(p["Delivery Hour"], errors="coerce").astype(int)
    p["timestamp"] = date + pd.to_timedelta(hour, unit="h")
    p["second_pass"] = p["Repeated Hour Flag"].astype(str).str.strip().eq("Y")
    hourly = p.groupby(["timestamp", "second_pass"], as_index=False)["price"].mean()
    return hourly.rename(columns={"price": "houston_price"})


def read_load():
    frames = []
    for path in sorted(glob.glob(f"{RAW}/*.xls*")):
        if "RTMLZHBSPP" in path:
            continue
        for _, d in pd.read_excel(path, sheet_name=None).items():
            time_col = [c for c in d.columns if "hour" in str(c).lower()][0]
            d = d.dropna(subset=[time_col, "COAST"])
            frames.append(pd.DataFrame({
                "timestamp": parse_hour_ending(d[time_col]),
                "coast_load": pd.to_numeric(d["COAST"], errors="coerce"),
            }))
    load = pd.concat(frames, ignore_index=True).dropna(subset=["timestamp"])
    # The second occurrence of a repeated fall hour is the second row with that timestamp
    load["second_pass"] = load.groupby("timestamp").cumcount().gt(0)
    return load


prices = read_prices()
load = read_load()

print("price rows:", len(prices), " load rows:", len(load))
print("duplicate keys - prices:", int(prices.duplicated(["timestamp", "second_pass"]).sum()),
      " load:", int(load.duplicated(["timestamp", "second_pass"]).sum()))

merged = prices.merge(load, on=["timestamp", "second_pass"], how="outer", indicator=True)
print("\nMatch status:")
print(merged["_merge"].value_counts().to_string())
print("\nBy year (both / price only / load only):")
by_year = merged.groupby(merged["timestamp"].dt.year)["_merge"].value_counts().unstack(fill_value=0)
print(by_year.to_string())

final = merged[merged["_merge"] == "both"].drop(columns="_merge").sort_values("timestamp")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
final.to_csv(OUT, index=False)
print(f"\nSaved {len(final)} hourly rows to {OUT}")