"""
Task 7: Export Water Map (GeoJSON) & Combined Time Series (CSV) for Teammates

IMPORTANT NOTE:
    ERA5-Land runoff ('era5_runoff_proxy_mm') in the exported CSV is a
    reanalysis model PROXY, NOT measured river discharge.

What this script does:
1. Builds the Sentinel-2 MNDWI water mask (> 0.0) for Haldia (2025-12-01 to 2026-12-01).
2. Converts the water pixels into clean vector polygons (reduceToVectors at 30 m scale),
   filters out tiny noise polygons (< 0.01 sq km), and adds 'area_sq_km' to each polygon.
3. Exports:
   - outputs/07_haldia_water_map.geojson    (water polygons for web dashboard)
   - outputs/07_haldia_study_area.geojson   (10 km Haldia boundary circle)
   - outputs/07_monthly_geospatial_summary.csv (merged monthly water + rainfall + runoff proxy)
"""

import json
import os
import ee
import pandas as pd

from config import (
    STUDY_AREA_NAME,
    OUTPUT_DIR,
    init_gee,
    get_study_area,
)

# --- Editable Settings ---
START_DATE = "2025-12-01"
END_DATE = "2026-12-01"
MAX_CLOUD_PCT = 30
MNDWI_THRESHOLD = 0.0
VECTOR_SCALE_M = 30       # 30 m keeps GeoJSON lightweight & fast for web maps
MIN_POLY_AREA_KM2 = 0.01  # Ignore tiny < 1 hectare speckles so GeoJSON stays clean


def mask_s2_clouds(image):
    """Mask clouds/cirrus using QA60 and scale reflectance."""
    qa = image.select("QA60")
    clear_mask = (
        qa.bitwiseAnd(1 << 10).eq(0)
        .And(qa.bitwiseAnd(1 << 11).eq(0))
    )
    return image.select("B.*").multiply(0.0001).updateMask(clear_mask)


def export_water_geojson(study_area):
    """Convert Sentinel-2 MNDWI water mask to GeoJSON polygons and save locally."""
    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(study_area)
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .map(mask_s2_clouds)
    )
    composite = s2_col.median().clip(study_area)
    mndwi = composite.normalizedDifference(["B3", "B11"])
    water_mask = mndwi.gt(MNDWI_THRESHOLD).selfMask()

    # Convert raster water mask (1s) into vector polygons
    water_vectors = water_mask.reduceToVectors(
        geometry=study_area,
        scale=VECTOR_SCALE_M,
        geometryType="polygon",
        eightConnected=False,
        maxPixels=1e9,
        bestEffort=True,
    )

    # Add area_sq_km property and filter out tiny noise polygons
    def add_area(feat):
        area_km2 = feat.geometry().area(maxError=10).divide(1e6)
        return feat.set({
            "area_sq_km": area_km2,
            "source": "Sentinel-2 MNDWI (> 0.0)",
            "study_area": STUDY_AREA_NAME,
        })

    water_clean = (
        water_vectors
        .map(add_area)
        .filter(ee.Filter.gte("area_sq_km", MIN_POLY_AREA_KM2))
    )

    print("Downloading water polygons from GEE...")
    geojson_data = water_clean.getInfo()

    water_path = os.path.join(OUTPUT_DIR, "07_haldia_water_map.geojson")
    with open(water_path, "w", encoding="utf-8") as f:
        json.dump(geojson_data, f)

    # Also export the study area boundary as GeoJSON
    boundary_fc = ee.FeatureCollection([
        ee.Feature(study_area, {"name": STUDY_AREA_NAME})
    ])
    boundary_path = os.path.join(OUTPUT_DIR, "07_haldia_study_area.geojson")
    with open(boundary_path, "w", encoding="utf-8") as f:
        json.dump(boundary_fc.getInfo(), f)

    poly_count = len(geojson_data.get("features", []))
    size_kb = os.path.getsize(water_path) / 1024.0
    print(f"Saved water GeoJSON     : {water_path} ({poly_count} polygons, {size_kb:.1f} KB)")
    print(f"Saved boundary GeoJSON  : {boundary_path}")


def export_master_monthly_csv():
    """Merge Task 4 (monthly water area) and Task 5 (monthly rainfall + runoff proxy)."""
    water_csv = os.path.join(OUTPUT_DIR, "04_monthly_water_area.csv")
    rain_csv = os.path.join(OUTPUT_DIR, "05_monthly_rainfall_runoff.csv")

    if not os.path.exists(water_csv) or not os.path.exists(rain_csv):
        raise FileNotFoundError("Missing Task 4 or Task 5 monthly CSVs.")

    df_water = pd.read_csv(water_csv)
    df_rain = pd.read_csv(rain_csv)

    # Outer merge on YYYY-MM so all months from both series are preserved
    df_merged = pd.merge(
        df_water[["date", "sar_water_sq_km", "s2_mndwi_water_sq_km"]],
        df_rain[["date", "rainfall_mm", "era5_runoff_proxy_mm"]],
        on="date",
        how="outer",
    ).sort_values("date").reset_index(drop=True)

    out_csv = os.path.join(OUTPUT_DIR, "07_monthly_geospatial_summary.csv")
    df_merged.to_csv(out_csv, index=False)
    print(f"Saved master monthly CSV: {out_csv} ({len(df_merged)} rows)")


def main():
    print("=== Task 7: Exporting GeoJSON & Master CSVs ===")
    print("NOTE: 'era5_runoff_proxy_mm' is a modelled PROXY, not measured discharge.\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    init_gee()
    study_area = get_study_area()

    export_water_geojson(study_area)
    export_master_monthly_csv()

    print("\nAll teammate-ready files are in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
