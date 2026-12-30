"""
Phase 0: UCI Household Electric Power Consumption feasibility trial run
Goals: confirm hourly-aggregated row count, missing ratio, consecutive missing segments, memory footprint
"""

import zipfile
import urllib.request
from pathlib import Path

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ---------- 1. Download (if not present) ----------
raw_path = DATA_DIR / "household_power_consumption.txt"
if not raw_path.exists():
    print("Downloading UCI dataset...")
    zip_path = DATA_DIR / "household_power_consumption.zip"
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)
    print("Done.")

# ---------- 2. Read (pandas 2.x compatible) ----------
print("\nReading raw file...")
dtype = {
    "Global_active_power": "float64",
    "Global_reactive_power": "float64",
    "Voltage": "float64",
    "Global_intensity": "float64",
    "Sub_metering_1": "float64",
    "Sub_metering_2": "float64",
    "Sub_metering_3": "float64",
}
df = pd.read_csv(
    raw_path,
    sep=";",
    na_values=["?"],
    dtype=dtype,
    low_memory=False,
)
print(f"Raw rows        : {len(df):,}")
print(f"Raw memory      : {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# merge Date + Time -> datetime
df["datetime"] = pd.to_datetime(
    df["Date"].astype(str) + " " + df["Time"].astype(str),
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce",
)
n_bad_dt = df["datetime"].isna().sum()
print(f"Unparseable datetime rows: {n_bad_dt}")
df = df.drop(columns=["Date", "Time"])

df = df.set_index("datetime").sort_index()
n_dup = df.index.duplicated().sum()
if n_dup:
    print(f"Dropping {n_dup} duplicate timestamps")
    df = df[~df.index.duplicated(keep="first")]
df.index.name = None

# ---------- 3. Raw missing ratio ----------
print("\n--- Raw missing ratio ---")
print((df.isna().mean() * 100).round(3).to_string())

# ---------- 4. Hourly resample ----------
hourly = df.resample("h").agg({
    "Global_active_power": "mean",
    "Global_reactive_power": "mean",
    "Voltage": "mean",
    "Global_intensity": "mean",
})
# Sub_metering keeps NaN via min_count=1
for col in ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
    hourly[col] = df[col].resample("h").sum(min_count=1)

print(f"\nHourly rows     : {len(hourly):,}")
print(f"Hourly memory   : {hourly.memory_usage(deep=True).sum() / 1e6:.1f} MB")

# ---------- 5. Hourly missing ratio ----------
print("\n--- Hourly missing ratio ---")
print((hourly.isna().mean() * 100).round(3).to_string())

# ---------- 6. Consecutive missing segment analysis ----------
print("\n--- Longest consecutive NaN per column ---")
for col in hourly.columns:
    isna = hourly[col].isna()
    if isna.any():
        groups = (isna != isna.shift()).cumsum()
        max_run = int(isna.groupby(groups).sum().max())
        n_missing = int(isna.sum())
        print(f"{col:24s} missing={n_missing:5d}  longest_run={max_run:4d} hours")
    else:
        print(f"{col:24s} missing=    0  longest_run=   0 hours")

# ---------- 7. Target variable distribution ----------
print("\n--- Target distribution (Global_active_power, hourly mean) ---")
print(hourly["Global_active_power"].describe().round(3).to_string())

# ---------- 8. Time coverage check ----------
expected_hours = (hourly.index.max() - hourly.index.min()).total_seconds() / 3600 + 1
print(f"\nTime span       : {hourly.index.min()} -> {hourly.index.max()}")
print(f"Expected hours  : {expected_hours:,.0f}")
print(f"Actual rows     : {len(hourly):,}")
print(f"Missing hours   : {expected_hours - len(hourly):,.0f}")

# ---------- 9. Save ----------
try:
    hourly.to_parquet(DATA_DIR / "hourly.parquet")
    print("\nSaved -> data/hourly.parquet")
except ImportError:
    hourly.to_csv(DATA_DIR / "hourly.csv")
    print("\nSaved -> data/hourly.csv (install pyarrow for parquet)")

isna = hourly["Global_active_power"].isna()
groups = (isna != isna.shift()).cumsum()
missing_runs = isna[isna].groupby(groups[isna]).size()
print(f"Number of missing segments: {len(missing_runs)}")
print("Top 10 longest segments (hours):")
print(missing_runs.sort_values(ascending=False).head(10).to_string())
print(f"\nTotal missing hours: {missing_runs.sum()}")
print(f"Estimated loss after 72h warm-up: "
      f"{missing_runs.sum() + 72 * len(missing_runs):,} hours "
      f"({(missing_runs.sum() + 72 * len(missing_runs)) / len(hourly) * 100:.2f}%)")
