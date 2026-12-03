"""
Task 4: Monthly Water Area Time Series (Last 3 Years: 2023-12 to 2026-11)

What this script does:
1. Loops over 36 months on Google Earth Engine servers (fast, single batch).
2. For each month, computes:
   - Sentinel-1 SAR water area (VV < -16.0 dB) -> works even through monsoon clouds!
   - Sentinel-2 MNDWI water area (> 0.0) -> skipped (NaN) if no cloud-free scenes exist.
3. Saves the monthly table to outputs/04_monthly_water_area.csv
   and plots a clean time series chart to outputs/04_monthly_water_area.png.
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
START_DATE = "2023-12-01"
NUM_MONTHS = 36           # 3 years: Dec 2023 -> Nov 2026
SAR_VV_THRESHOLD = -16.0  # dB
MNDWI_THRESHOLD = 0.0
S2_MAX_CLOUD_PCT = 60     # Allow up to 60% scene cloud since QA60 masks cloudy pixels
AREA_SCALE_M = 20         # 20 m pixel scale (fast for 36-month server computation)


def mask_s2_clouds(image):
    """Mask clouds/cirrus using QA60 and scale reflectance (keep timestamp!)."""
    qa = image.select("QA60")
    clear_mask = (
        qa.bitwiseAnd(1 << 10).eq(0)
        .And(qa.bitwiseAnd(1 << 11).eq(0))
    )
    return (
        image.select("B.*")
        .multiply(0.0001)
        .updateMask(clear_mask)
        .copyProperties(image, ["system:time_start"])
    )


def reduce_speckle(image):
    """Smooth Sentinel-1 VV backscatter with a 30 m focal mean (keep timestamp!)."""
    return (
        image.select("VV")
        .focal_mean(radius=30, units="meters")
        .rename("VV")
        .copyProperties(image, ["system:time_start"])
    )


def main():
    print("=== Task 4: 3-Year Monthly Water Area Time Series ===")
    init_gee()
    study_area = get_study_area()

    # Load base collections once for the full 3-year window
    start_ee = ee.Date(START_DATE)
    end_ee = start_ee.advance(NUM_MONTHS, "month")

    s1_all = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(study_area)
        .filterDate(start_ee, end_ee)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .map(reduce_speckle)
    )

    s2_all = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(study_area)
        .filterDate(start_ee, end_ee)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", S2_MAX_CLOUD_PCT))
        .map(mask_s2_clouds)
    )

    def compute_month(month_offset):
        m_start = start_ee.advance(month_offset, "month")
        m_end = m_start.advance(1, "month")
        date_str = m_start.format("YYYY-MM")

        # --- Sentinel-1 SAR water area ---
        s1_m = s1_all.filterDate(m_start, m_end)
        s1_count = s1_m.size()

        def calc_s1_area():
            vv = s1_m.median().clip(study_area)
            water = vv.lt(SAR_VV_THRESHOLD).selfMask()
            stats = water.multiply(ee.Image.pixelArea()).reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=study_area,
                scale=AREA_SCALE_M,
                maxPixels=1e9,
            )
            return ee.Number(stats.get("VV")).divide(1e6)

        sar_km2 = ee.Algorithms.If(s1_count.gt(0), calc_s1_area(), -1)

        # --- Sentinel-2 MNDWI water area ---
        s2_m = s2_all.filterDate(m_start, m_end)
        s2_count = s2_m.size()

        def calc_s2_area():
            comp = s2_m.median().clip(study_area)
            mndwi = comp.normalizedDifference(["B3", "B11"]).rename("MNDWI")
            water = mndwi.gt(MNDWI_THRESHOLD).selfMask()
            stats = water.multiply(ee.Image.pixelArea()).reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=study_area,
                scale=AREA_SCALE_M,
                maxPixels=1e9,
            )
            return ee.Number(stats.get("MNDWI")).divide(1e6)

        mndwi_km2 = ee.Algorithms.If(s2_count.gt(0), calc_s2_area(), -1)

        return ee.Feature(
            None,
            {
                "date": date_str,
                "sar_water_sq_km": sar_km2,
                "s2_mndwi_water_sq_km": mndwi_km2,
                "s1_scenes": s1_count,
                "s2_scenes": s2_count,
            },
        )

    print(f"Fetching {NUM_MONTHS} months of data from GEE in batches of 6...")
    batch_size = 6
    results = []
    for start_idx in range(0, NUM_MONTHS, batch_size):
        end_idx = min(start_idx + batch_size - 1, NUM_MONTHS - 1)
        print(f"  Processing months {start_idx + 1} to {end_idx + 1}...")
        month_indices = ee.List.sequence(start_idx, end_idx)
        fc = ee.FeatureCollection(month_indices.map(compute_month))
        results.extend(fc.getInfo()["features"])

    # Convert GEE response to a clean pandas DataFrame
    rows = [feat["properties"] for feat in results]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m")
    df = df.sort_values("date").reset_index(drop=True)

    # Replace -1 sentinel values with NaN (missing month)
    df["sar_water_sq_km"] = df["sar_water_sq_km"].replace(-1, float("nan")).round(2)
    df["s2_mndwi_water_sq_km"] = df["s2_mndwi_water_sq_km"].replace(-1, float("nan")).round(2)

    # Save CSV
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, "04_monthly_water_area.csv")
    df_out = df.copy()
    df_out["date"] = df_out["date"].dt.strftime("%Y-%m")
    df_out.to_csv(csv_path, index=False)

    print("\n--- Summary Statistics (sq km) ---")
    print(f"SAR   min: {df['sar_water_sq_km'].min():.2f}, max: {df['sar_water_sq_km'].max():.2f}, mean: {df['sar_water_sq_km'].mean():.2f}")
    print(f"MNDWI min: {df['s2_mndwi_water_sq_km'].min():.2f}, max: {df['s2_mndwi_water_sq_km'].max():.2f}, mean: {df['s2_mndwi_water_sq_km'].mean():.2f}")
    print(f"Months with valid S1 data: {df['sar_water_sq_km'].notna().sum()} / {NUM_MONTHS}")
    print(f"Months with valid S2 data: {df['s2_mndwi_water_sq_km'].notna().sum()} / {NUM_MONTHS}")
    print(f"Saved CSV to: {csv_path}")

    # Plot time series chart
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(
        df["date"],
        df["sar_water_sq_km"],
        marker="o",
        linewidth=2,
        color="#FF8C00",
        label="Sentinel-1 SAR Water (VV < -16 dB)",
    )
    ax.plot(
        df["date"],
        df["s2_mndwi_water_sq_km"],
        marker="s",
        linewidth=2,
        linestyle="--",
        color="#1E90FF",
        label="Sentinel-2 MNDWI Water (> 0.0)",
    )

    ax.set_title(f"Monthly Surface Water Area — {STUDY_AREA_NAME} (3 Years)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Water Area (sq km)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    chart_path = os.path.join(OUTPUT_DIR, "04_monthly_water_area.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved chart to: {chart_path}")


if __name__ == "__main__":
    main()
