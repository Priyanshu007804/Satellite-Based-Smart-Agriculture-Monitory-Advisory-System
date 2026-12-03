"""
Task 2: Sentinel-2 Cloud-Masked Composite & NDWI / MNDWI Water Maps

What this script does:
1. Loads Sentinel-2 Surface Reflectance images (COPERNICUS/S2_SR_HARMONIZED)
   over the Haldia study area.
2. Masks out clouds and cirrus using the QA60 quality band.
3. Builds a cloud-free median composite image.
4. Computes two water indices:
   - NDWI  = (Green - NIR) / (Green + NIR)     -> (B3 - B8) / (B3 + B8)
   - MNDWI = (Green - SWIR1) / (Green + SWIR1) -> (B3 - B11) / (B3 + B11)
5. Creates binary water masks (index > 0), calculates water area in sq km,
   and saves an interactive HTML map to outputs/02_sentinel2_water_map.html.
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

# --- Editable Date Range (last 12 months) ---
START_DATE = "2025-12-01"
END_DATE = "2026-12-01"
MAX_CLOUD_PCT = 30  # Ignore scenes with >30% cloud cover before pixel masking
WATER_THRESHOLD = 0.0  # Standard baseline threshold (> 0 means water)


def mask_s2_clouds(image):
    """
    Mask clouds and cirrus in Sentinel-2 using the QA60 band,
    then scale reflectance values to 0.0 - 1.0.
    """
    qa = image.select("QA60")
    # Bit 10 = opaque clouds, Bit 11 = cirrus clouds
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11

    # Keep only pixels where both cloud and cirrus bits are 0 (clear sky)
    clear_mask = (
        qa.bitwiseAnd(cloud_bit_mask).eq(0)
        .And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))
    )

    # Scale optical bands (B1..B12) by 0.0001 to convert to surface reflectance
    scaled = image.select("B.*").multiply(0.0001)
    return scaled.updateMask(clear_mask).copyProperties(image, ["system:time_start"])


def compute_water_area_sq_km(water_mask, study_area, scale=10):
    """
    Calculate total water area (sq km) inside study_area from a binary (0/1) mask.
    """
    pixel_area = water_mask.selfMask().multiply(ee.Image.pixelArea())
    stats = pixel_area.reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=study_area,
        scale=scale,
        maxPixels=1e9,
    )
    area_m2 = ee.Number(stats.values().get(0))
    return area_m2.divide(1e6).getInfo()


def main():
    print("=== Task 2: Sentinel-2 Cloud-Masked Composite & Water Mapping ===")
    init_gee()
    study_area = get_study_area()

    # 1. Load Sentinel-2 collection filtered by area, date, and cloud cover
    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(study_area)
        .filterDate(START_DATE, END_DATE)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .map(mask_s2_clouds)
    )

    image_count = s2_col.size().getInfo()
    print(f"Study Area : {STUDY_AREA_NAME}")
    print(f"Date Range : {START_DATE} to {END_DATE}")
    print(f"Images used: {image_count} (scenes with < {MAX_CLOUD_PCT}% cloud)")

    if image_count == 0:
        raise RuntimeError("No Sentinel-2 images found. Try widening dates or MAX_CLOUD_PCT.")

    # 2. Build cloud-free median composite clipped to our study area
    composite = s2_col.median().clip(study_area)

    # 3. Compute NDWI and MNDWI
    # NDWI uses Green (B3) and Near-Infrared (B8)
    ndwi = composite.normalizedDifference(["B3", "B8"]).rename("NDWI")
    # MNDWI uses Green (B3) and Short-Wave Infrared 1 (B11)
    mndwi = composite.normalizedDifference(["B3", "B11"]).rename("MNDWI")

    # 4. Binary water masks (1 where index > WATER_THRESHOLD, else 0)
    ndwi_water = ndwi.gt(WATER_THRESHOLD).rename("NDWI_Water")
    mndwi_water = mndwi.gt(WATER_THRESHOLD).rename("MNDWI_Water")

    # 5. Compute water area in sq km
    ndwi_area = compute_water_area_sq_km(ndwi_water, study_area, scale=10)
    mndwi_area = compute_water_area_sq_km(mndwi_water, study_area, scale=10)

    print(f"NDWI  Water Area (> {WATER_THRESHOLD}): {ndwi_area:.2f} sq km")
    print(f"MNDWI Water Area (> {WATER_THRESHOLD}): {mndwi_area:.2f} sq km")

    # 6. Save interactive HTML map with all layers
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    map_path = os.path.join(OUTPUT_DIR, "02_sentinel2_water_map.html")

    m = geemap.Map(center=[CENTER_LAT, CENTER_LON], zoom=11)

    # True Color RGB layer
    m.addLayer(
        composite,
        {"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.3},
        "Sentinel-2 True Color (RGB)",
    )
    # Continuous NDWI and MNDWI
    m.addLayer(
        ndwi,
        {"min": -0.5, "max": 0.5, "palette": ["brown", "white", "blue"]},
        "NDWI (continuous)",
        shown=False,
    )
    m.addLayer(
        mndwi,
        {"min": -0.5, "max": 0.5, "palette": ["brown", "white", "cyan"]},
        "MNDWI (continuous)",
        shown=False,
    )
    # Binary water masks
    m.addLayer(
        ndwi_water.selfMask(),
        {"palette": ["#1E90FF"]},
        f"NDWI Water (> {WATER_THRESHOLD})",
    )
    m.addLayer(
        mndwi_water.selfMask(),
        {"palette": ["#00FFFF"]},
        f"MNDWI Water (> {WATER_THRESHOLD})",
    )
    m.addLayer(study_area, {"color": "yellow"}, "Study Area Boundary", shown=False)

    m.to_html(map_path)
    print(f"Saved interactive water map to: {map_path}")


if __name__ == "__main__":
    main()
