import glob
import pandas as pd

FOLDER = "data/raw"          # folder with the RTMLZHBSPP_*.xlsx files
ZONE = "LZ_HOUSTON"
THRESHOLDS = [100, 200, 300, 500]

rows = []
for path in sorted(glob.glob(f"{FOLDER}/*RTMLZHBSPP*.xlsx")):
    year = path.split("_")[-1].split(".")[0]
    sheets = pd.read_excel(path, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    df = df.dropna(subset=["Delivery Interval", "Settlement Point Name"])
    df = df[(df["Settlement Point Name"] == ZONE) & (df["Settlement Point Type"] == "LZ")]
    df["price"] = pd.to_numeric(df["Settlement Point Price"], errors="coerce")
    hourly = df.groupby(["Delivery Date", "Delivery Hour"])["price"].mean()
    row = {"year": year, "hours": len(hourly), "median": round(hourly.median(), 1)}
    for t in THRESHOLDS:
        row[f">${t}"] = int((hourly > t).sum())
    rows.append(row)

print(pd.DataFrame(rows).to_string(index=False))

