#

import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(HERE, ".env")
print(".env exists:", os.path.exists(ENV_PATH))
if os.path.exists(ENV_PATH):
    with open(ENV_PATH) as f:
        print("variable names in .env:", [line.split("=")[0] for line in f if "=" in line])

load_dotenv(ENV_PATH)
KEY = os.getenv("EIA_API_KEY")
if not KEY:
    raise SystemExit("EIA_API_KEY still not found. See the variable names printed above.")
print("key loaded: True")

URL = "https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/"
FUELS = {"WND": "wind_mw", "SUN": "solar_mw"}
HOUSTON = "data/processed/houston_hourly.csv"
RAW_OUT = "data/processed/eia_wind_solar_raw.csv"
OUT = "data/processed/houston_hourly_full.csv"


def fetch_year(fuel, year):
    rows, offset = [], 0
    while True:
        params = {
            "api_key": KEY,
            "frequency": "hourly",
            "data[]": "value",
            "facets[respondent][]": "ERCO",
            "facets[fueltype][]": fuel,
            "start": f"{year}-01-01T00",
            "end": f"{year}-12-31T23",
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": 5000,
        }
        r = requests.get(URL, params=params, timeout=60)
        if r.status_code != 200:
            print(f"  {fuel} {year}: HTTP {r.status_code}")
            return rows
        body = r.json()
        if "response" not in body:
            print(f"  {fuel} {year}: {body.get('error', 'unexpected reply')}")
            return rows
        data = body["response"]["data"]
        rows.extend(data)
        offset += len(data)
        if not data or offset >= int(body["response"]["total"]):
            return rows
        time.sleep(0.2)


os.makedirs("data/processed", exist_ok=True)
all_rows = []
for fuel in FUELS:
    for year in range(2011, 2027):
        rows = fetch_year(fuel, year)
        print(f"{fuel} {year}: {len(rows)} rows")
        all_rows.extend(rows)

raw = pd.DataFrame(all_rows)
if raw.empty:
    raise SystemExit("No data came back. Paste the messages above.")
raw.to_csv(RAW_OUT, index=False)
print("Fuel types returned:", sorted(raw["fueltype"].unique()))

# EIA periods are UTC hours. Convert to Houston local time, keeping the hour-starting convention.
raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
raw["timestamp"] = (pd.to_datetime(raw["period"], format="%Y-%m-%dT%H", utc=True)
                    .dt.tz_convert("America/Chicago").dt.tz_localize(None))
raw["second_pass"] = raw.groupby(["timestamp", "fueltype"]).cumcount().gt(0)
gen = (raw.pivot(index=["timestamp", "second_pass"], columns="fueltype", values="value")
          .rename(columns=FUELS).reset_index())
for col in FUELS.values():
    if col not in gen.columns:
        gen[col] = pd.NA

houston = pd.read_csv(HOUSTON, parse_dates=["timestamp"])
full = houston.merge(gen, on=["timestamp", "second_pass"], how="left")
full.to_csv(OUT, index=False)
print(f"\nSaved {len(full)} rows to {OUT}")

print("\nShare of hours with data, by year:")
cov = (full.assign(year=full["timestamp"].dt.year)
           .groupby("year")[["wind_mw", "solar_mw"]]
           .agg(lambda s: s.notna().mean()).round(3))
print(cov.to_string())

print("\nAverage solar by local hour (hour 0 should be about 0 if the timing is right):")
print(full.groupby(full["timestamp"].dt.hour)["solar_mw"].mean().round(0).to_string())