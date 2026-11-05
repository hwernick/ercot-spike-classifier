# Reads every price file, filters the rows to Houston, averages the four 15-minute prices in each hour, counts how many
# hours in each year were above $100, $200, $300, and $500, then prints the table.

import glob #finds files by pattern and uses * as a wildcard
import os #lets script interact with kernel
import pandas as pd #for working with tables

RAW = "data/raw"
OUT = "data/processed/houston_hourly.csv"
ZONE = "LZ_HOUSTON"

print("Running from folder:", os.getcwd())
price_files = sorted(glob.glob(f"{RAW}/*RTMLZHBSPP*.xlsx"))
load_files = sorted(
    p for p in glob.glob(f"{RAW}/*.xls*")
    if "load" in os.path.basename(p).lower() and "RTMLZHBSPP" not in p
)
print("Price files:", len(price_files), " Load files:", len(load_files))
if not price_files or not load_files:
    raise SystemExit("Found no files. Make sure this script is in the project root, not inside data/.")


def parse_hour_ending(series):
    """Hour-ending label -> hour-starting timestamp. '24:00' means midnight at the end of that day."""
    s = series.astype(str).str.strip()
    is24 = s.str.contains(r"\s24:00", regex=True)
    s = s.str.replace(r"\s24:00(:00)?(\.\d+)?$", " 00:00:00", regex=True)
    ts = pd.to_datetime(s, errors="coerce", format="mixed").dt.round("h")
    ts = ts + pd.to_timedelta(is24.astype(int), unit="D")
    return ts - pd.Timedelta(hours=1)


def read_prices():
    frames = []
    for path in price_files:
        for _, d in pd.read_excel(path, sheet_name=None).items():
            d = d.dropna(subset=["Delivery Interval", "Settlement Point Name"])
            d = d[(d["Settlement Point Name"] == ZONE) & (d["Settlement Point Type"] == "LZ")]
            frames.append(d)
    p = pd.concat(frames, ignore_index=True)
    p["price"] = pd.to_numeric(p["Settlement Point Price"], errors="coerce")
    date = pd.to_datetime(p["Delivery Date"].astype(str).str[:10], format="mixed")
    hour = pd.to_numeric(p["Delivery Hour"], errors="coerce")
    p["timestamp"] = date + pd.to_timedelta(hour - 1, unit="h")
    flag = p["Repeated Hour Flag"] if "Repeated Hour Flag" in p.columns else "N"
    p["second_pass"] = pd.Series(flag, index=p.index).astype(str).str.strip().str.upper().eq("Y")
    hourly = p.groupby(["timestamp", "second_pass"], as_index=False)["price"].mean()
    return hourly.rename(columns={"price": "houston_price"})


def read_load():
    frames = []
    for path in load_files:
        for _, d in pd.read_excel(path, sheet_name=None).items():
            time_col = next(c for c in d.columns if "hour" in str(c).lower())
            d = d.dropna(subset=[time_col, "COAST"])
            frames.append(pd.DataFrame({
                "timestamp": parse_hour_ending(d[time_col]),
                "coast_load": pd.to_numeric(d["COAST"], errors="coerce"),
            }))
    load = pd.concat(frames, ignore_index=True).dropna(subset=["timestamp"])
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
print("\nBy year (both / left_only = price only / right_only = load only):")
print(merged.groupby(merged["timestamp"].dt.year)["_merge"].value_counts().unstack(fill_value=0).to_string())

final = merged[merged["_merge"] == "both"].drop(columns="_merge").sort_values("timestamp")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
final.to_csv(OUT, index=False)
print(f"\nSaved {len(final)} rows to {OUT}")