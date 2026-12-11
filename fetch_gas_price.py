# Daily Henry Hub natural gas spot price ($/MMBtu), needed for the scarcity-hour label.
#
# Reads EIA's daily Henry Hub file (series RNGWHHD) from data/raw/RNGWHHDd.xls, the file you get from EIA's
# "Henry Hub Natural Gas Spot Price" page (Daily, Download Data (XLS File)). If that file is missing and EIA_API_KEY
# is set in .env, it downloads the same series from EIA's API instead.
#
# Output: data/processed/henry_hub_daily.csv with one row per trading day (date, henry_hub).

import os
import pandas as pd

XLS = "data/raw/RNGWHHDd.xls"
OUT = "data/processed/henry_hub_daily.csv"
START = "2018-12-01"   # a little before the model table starts, so the first hours have a previous trading day


def from_xls(path):
    d = pd.read_excel(path, sheet_name="Data 1", skiprows=2)
    d = d.iloc[:, :2]
    d.columns = ["date", "henry_hub"]
    return d


def from_api():
    import requests
    from dotenv import load_dotenv
    load_dotenv()
    key = os.environ["EIA_API_KEY"]
    url = "https://api.eia.gov/v2/natural-gas/pri/fut/data/"
    rows, offset = [], 0
    while True:
        r = requests.get(url, params={
            "api_key": key, "frequency": "daily", "data[0]": "value", "facets[series][]": "RNGWHHD",
            "start": START, "sort[0][column]": "period", "sort[0][direction]": "asc",
            "offset": offset, "length": 5000}, timeout=60)
        r.raise_for_status()
        data = r.json()["response"]["data"]
        rows += data
        if len(data) < 5000:
            break
        offset += 5000
    d = pd.DataFrame(rows)
    return pd.DataFrame({"date": d["period"], "henry_hub": d["value"]})


gas = from_xls(XLS) if os.path.exists(XLS) else from_api()
gas["date"] = pd.to_datetime(gas["date"], errors="coerce")
gas["henry_hub"] = pd.to_numeric(gas["henry_hub"], errors="coerce")
gas = gas.dropna().sort_values("date").drop_duplicates("date")
gas = gas[gas["date"] >= START].reset_index(drop=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
gas.to_csv(OUT, index=False)
print(f"{len(gas)} trading days, {gas['date'].min().date()} to {gas['date'].max().date()}")
print(gas.groupby(gas["date"].dt.year)["henry_hub"].agg(["count", "mean", "min", "max"]).round(2).to_string())
print(f"Saved to {OUT}")
