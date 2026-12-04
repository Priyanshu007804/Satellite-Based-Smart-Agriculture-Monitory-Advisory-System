"""
Task 5: Rainfall (CHIRPS) and Runoff Proxy (ERA5-Land) Time Series

IMPORTANT NOTE:
    ERA5-Land runoff ('runoff_sum') is a reanalysis model PROXY, NOT measured
    river discharge from a gauge station. We use it here as a consistent,
    area-wide baseline target until local gauge data is available.

What this script does:
1. Loads daily CHIRPS rainfall (UCSB-CHG/CHIRPS/DAILY, band 'precipitation' in mm).
2. Loads daily ERA5-Land runoff (ECMWF/ERA5_LAND/DAILY_AGGR, band 'runoff_sum' in m -> *1000 for mm).
3. Computes daily spatial averages over the Haldia study area for ~3 years.
4. Saves:
   - outputs/05_daily_rainfall_runoff.csv
   - outputs/05_monthly_rainfall_runoff.csv
   - outputs/05_rainfall_vs_runoff.png (Time series + Scatter plot)
"""

import os
import ee
import pandas as pd
import matplotlib.pyplot as plt

from config import (
    STUDY_AREA_NAME,
    OUTPUT_DIR,
    init_gee,
    get_study_area,
)

# --- Editable Settings ---
# 3-year window (adjust if needed)
START_DATE = "2023-10-01"
END_DATE = "2026-10-01"
REDUCE_SCALE_M = 5000  # ~5 km matches CHIRPS grid; fast & clean for Haldia 10 km buffer


def fetch_daily_series(collection, band_name, study_area, start_str, end_str, scale_factor=1.0):
    """
    Fetch daily spatial mean over study_area in 6-month batches to avoid GEE limits.
    Returns a DataFrame with columns: ['date', band_name].
    """
    start_dt = pd.to_datetime(start_str)
    end_dt = pd.to_datetime(end_str)

    rows = []
    cur = start_dt
    while cur < end_dt:
        nxt = min(cur + pd.DateOffset(months=6), end_dt)
        c_str = cur.strftime("%Y-%m-%d")
        n_str = nxt.strftime("%Y-%m-%d")
        print(f"  Fetching {band_name}: {c_str} to {n_str}...")

        sub = collection.filterDate(c_str, n_str)

        def extract_day(img):
            stats = img.select(band_name).reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=study_area,
                scale=REDUCE_SCALE_M,
                maxPixels=1e8,
            )
            val = ee.Number(stats.get(band_name)).multiply(scale_factor)
            return ee.Feature(
                None,
                {
                    "date": img.date().format("YYYY-MM-dd"),
                    band_name: val,
                },
            )

        fc = ee.FeatureCollection(sub.map(extract_day))
        feats = fc.getInfo()["features"]
        for f in feats:
            props = f["properties"]
            if props.get(band_name) is not None:
                rows.append({"date": props["date"], band_name: props[band_name]})

        cur = nxt

    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return df


def main():
    print("=== Task 5: CHIRPS Rainfall vs ERA5-Land Runoff (PROXY) ===")
    print("NOTE: ERA5-Land runoff is a modelled PROXY, not measured river discharge.\n")

    init_gee()
    study_area = get_study_area()

    # 1. CHIRPS Daily Rainfall (mm/day)
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterBounds(study_area)
    df_rain = fetch_daily_series(
        chirps, "precipitation", study_area, START_DATE, END_DATE, scale_factor=1.0
    ).rename(columns={"precipitation": "rainfall_mm"})

    # 2. ERA5-Land Daily Runoff (m/day -> * 1000 = mm/day)
    era5 = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterBounds(study_area)
    df_runoff = fetch_daily_series(
        era5, "runoff_sum", study_area, START_DATE, END_DATE, scale_factor=1000.0
    ).rename(columns={"runoff_sum": "era5_runoff_proxy_mm"})

    # 3. Merge on overlapping dates
    df_daily = pd.merge(df_rain, df_runoff, on="date", how="inner")
    df_daily["rainfall_mm"] = df_daily["rainfall_mm"].round(3)
    df_daily["era5_runoff_proxy_mm"] = df_daily["era5_runoff_proxy_mm"].round(3)

    print(f"\nOverlapping daily records: {len(df_daily)}")
    print(f"Date range covered       : {df_daily['date'].min().date()} to {df_daily['date'].max().date()}")
    print(f"Mean daily rainfall      : {df_daily['rainfall_mm'].mean():.2f} mm/day")
    print(f"Max  daily rainfall      : {df_daily['rainfall_mm'].max():.2f} mm/day")
    print(f"Mean daily runoff (proxy): {df_daily['era5_runoff_proxy_mm'].mean():.2f} mm/day")
    print(f"Max  daily runoff (proxy): {df_daily['era5_runoff_proxy_mm'].max():.2f} mm/day")

    # 4. Aggregate to Monthly totals for easy visualization & comparison
    df_daily_idx = df_daily.set_index("date")
    df_monthly = df_daily_idx.resample("MS").sum().reset_index()
    df_monthly["rainfall_mm"] = df_monthly["rainfall_mm"].round(2)
    df_monthly["era5_runoff_proxy_mm"] = df_monthly["era5_runoff_proxy_mm"].round(2)

    # 5. Save CSVs
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    daily_csv = os.path.join(OUTPUT_DIR, "05_daily_rainfall_runoff.csv")
    monthly_csv = os.path.join(OUTPUT_DIR, "05_monthly_rainfall_runoff.csv")

    df_daily_out = df_daily.copy()
    df_daily_out["date"] = df_daily_out["date"].dt.strftime("%Y-%m-%d")
    df_daily_out.to_csv(daily_csv, index=False)

    df_monthly_out = df_monthly.copy()
    df_monthly_out["date"] = df_monthly_out["date"].dt.strftime("%Y-%m")
    df_monthly_out.to_csv(monthly_csv, index=False)

    print(f"\nSaved daily CSV   : {daily_csv}")
    print(f"Saved monthly CSV : {monthly_csv}")

    # 6. Plot Monthly Rainfall vs ERA5-Land Runoff Proxy
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [1.3, 1]})

    # Top panel: Monthly time series (bars for rainfall, line for runoff proxy)
    ax1.bar(
        df_monthly["date"],
        df_monthly["rainfall_mm"],
        width=20,
        color="#4DA6FF",
        alpha=0.75,
        label="CHIRPS Rainfall (mm/month)",
    )
    ax1.plot(
        df_monthly["date"],
        df_monthly["era5_runoff_proxy_mm"],
        color="#D9480F",
        marker="o",
        linewidth=2,
        label="ERA5-Land Runoff PROXY (mm/month)",
    )
    ax1.set_title(
        f"Monthly Rainfall vs ERA5-Land Runoff (PROXY) — {STUDY_AREA_NAME}\n"
        "Note: ERA5-Land runoff is a reanalysis model PROXY, not measured river discharge.",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("Depth (mm / month)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # Bottom panel: Scatter plot (Monthly Rainfall vs Monthly Runoff Proxy)
    ax2.scatter(
        df_monthly["rainfall_mm"],
        df_monthly["era5_runoff_proxy_mm"],
        color="#2B8A3E",
        alpha=0.8,
        edgecolors="black",
        s=60,
    )
    ax2.set_title("Monthly Rainfall vs ERA5-Land Runoff (PROXY) — Scatter", fontsize=11)
    ax2.set_xlabel("CHIRPS Monthly Rainfall (mm)")
    ax2.set_ylabel("ERA5-Land Runoff PROXY (mm)")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "05_rainfall_vs_runoff.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved chart       : {chart_path}")


if __name__ == "__main__":
    main()
