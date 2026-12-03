"""
Task 3: Sentinel-1 SAR Water Mask & Comparison with Sentinel-2 NDWI

What this script does:
1. Loads Sentinel-1 GRD radar images (COPERNICUS/S1_GRD, IW mode, VV polarization)
   over the Haldia study area for the same date range as Task 2.
2. Applies a simple spatial smoothing filter (focal_mean) to reduce radar speckle noise.
3. Builds a median VV backscatter composite (in decibels, dB).
4. Creates a SAR water mask using a threshold (VV < -16.0 dB), because calm water
   acts like a smooth mirror and reflects radar away from the satellite.
5. Compares the SAR water mask against the Sentinel-2 NDWI water mask:
   - Water area (sq km) for each
   - Overlap (Both say water), SAR-only, and NDWI-only areas
   - IoU (Intersection over Union) and Overall Pixel Agreement (%)
6. Saves an interactive comparison map to outputs/03_s1_vs_ndwi_map.html.
"""

import os
import ee
import geemap

from config import (
    STUDY_AREA_NAME,
    CENTER_LAT,
    CENTER_LON,
    OUTPUT_DIR,
    init_gee,
    get_study_area,
)

# --- Editable Settings (same date window as Task 2 for fair comparison) ---
START_DATE = "2025-12-01"
END_DATE = "2026-12-01"
SAR_VV_THRESHOLD = -16.0  # dB: pixels darker than this are classified as water
NDWI_THRESHOLD = 0.0      # Sentinel-2 NDWI threshold from Task 2
MAX_CLOUD_PCT = 30


def mask_s2_clouds(image):
    """Mask clouds and cirrus in Sentinel-2 using QA60 and scale reflectance."""
    qa = image.select("QA60")
    clear_mask = (
        qa.bitwiseAnd(1 << 10).eq(0)
        .And(qa.bitwiseAnd(1 << 11).eq(0))
    )
    return image.select("B.*").multiply(0.0001).updateMask(clear_mask)


def reduce_speckle(image):
    """Apply a 30m smoothing filter to reduce radar speckle (grainy noise)."""
    smoothed = image.select("VV").focal_mean(radius=30, units="meters")
    return smoothed.rename("VV").copyProperties(image, ["system:time_start"])


def area_sq_km(binary_mask, study_area, scale=10):
    """Compute area in sq km where binary_mask == 1."""
    pixel_area = binary_mask.selfMask().multiply(ee.Image.pixelArea())
    stats = pixel_area.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=study_area,
        scale=scale,
        maxPixels=1e9,
    )
    return ee.Number(stats.values().get(0)).divide(1e6).getInfo()


def main():
    print("=== Task 3: Sentinel-1 SAR Water Mask vs Sentinel-2 NDWI ===")
    init_gee()
    study_area = get_study_area()

    # 1. Load Sentinel-1 SAR (IW mode, VV polarization)
    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(study_area)
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .map(reduce_speckle)
    )
    s1_count = s1_col.size().getInfo()
    print(f"Study Area        : {STUDY_AREA_NAME}")
    print(f"Date Range        : {START_DATE} to {END_DATE}")
    print(f"Sentinel-1 scenes : {s1_count}")

    if s1_count == 0:
        raise RuntimeError("No Sentinel-1 scenes found for this area/date range.")

    # Median VV backscatter composite (in dB)
    s1_vv = s1_col.median().clip(study_area)
    sar_water = s1_vv.lt(SAR_VV_THRESHOLD).rename("SAR_Water")

    # 2. Load Sentinel-2 NDWI water mask for comparison
    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(study_area)
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .map(mask_s2_clouds)
    )
    s2_composite = s2_col.median().clip(study_area)
    ndwi = s2_composite.normalizedDifference(["B3", "B8"]).rename("NDWI")
    ndwi_water = ndwi.gt(NDWI_THRESHOLD).rename("NDWI_Water")

    # 3. Compare SAR and NDWI water masks pixel by pixel
    both_water = sar_water.And(ndwi_water)
    both_land = sar_water.Not().And(ndwi_water.Not())
    sar_only = sar_water.And(ndwi_water.Not())
    ndwi_only = ndwi_water.And(sar_water.Not())
    either_water = sar_water.Or(ndwi_water)

    sar_km2 = area_sq_km(sar_water, study_area)
    ndwi_km2 = area_sq_km(ndwi_water, study_area)
    both_km2 = area_sq_km(both_water, study_area)
    both_land_km2 = area_sq_km(both_land, study_area)
    sar_only_km2 = area_sq_km(sar_only, study_area)
    ndwi_only_km2 = area_sq_km(ndwi_only, study_area)
    either_km2 = area_sq_km(either_water, study_area)

    total_km2 = both_km2 + both_land_km2 + sar_only_km2 + ndwi_only_km2
    iou = (both_km2 / either_km2) if either_km2 > 0 else 0.0
    agreement_pct = ((both_km2 + both_land_km2) / total_km2 * 100.0) if total_km2 > 0 else 0.0

    print("\n--- Comparison Results ---")
    print(f"SAR  Water Area (VV < {SAR_VV_THRESHOLD} dB) : {sar_km2:.2f} sq km")
    print(f"NDWI Water Area (> {NDWI_THRESHOLD})        : {ndwi_km2:.2f} sq km")
    print(f"Both Agree Water (Overlap)        : {both_km2:.2f} sq km")
    print(f"SAR-only Water                    : {sar_only_km2:.2f} sq km")
    print(f"NDWI-only Water                   : {ndwi_only_km2:.2f} sq km")
    print(f"IoU (Intersection over Union)     : {iou:.3f}")
    print(f"Overall Pixel Agreement           : {agreement_pct:.2f}%")

    # 4. Create a 3-class comparison image for visualization:
    #    1 = Both Agree Water (Blue), 2 = SAR-only (Orange), 3 = NDWI-only (Cyan)
    comparison = (
        ee.Image(0)
        .where(both_water, 1)
        .where(sar_only, 2)
        .where(ndwi_only, 3)
        .selfMask()
        .clip(study_area)
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    map_path = os.path.join(OUTPUT_DIR, "03_s1_vs_ndwi_map.html")

    m = geemap.Map(center=[CENTER_LAT, CENTER_LON], zoom=11)
    m.addLayer(s1_vv, {"min": -25, "max": 0}, "Sentinel-1 VV (dB)", shown=False)
    m.addLayer(sar_water.selfMask(), {"palette": ["#FF8C00"]}, "SAR Water Mask", shown=False)
    m.addLayer(ndwi_water.selfMask(), {"palette": ["#00FFFF"]}, "NDWI Water Mask", shown=False)
    m.addLayer(
        comparison,
        {"min": 1, "max": 3, "palette": ["#1E90FF", "#FF8C00", "#00FFFF"]},
        "Comparison (Blue=Both, Orange=SAR-only, Cyan=NDWI-only)",
    )
    m.to_html(map_path)
    print(f"\nSaved comparison map to: {map_path}")


if __name__ == "__main__":
    main()
