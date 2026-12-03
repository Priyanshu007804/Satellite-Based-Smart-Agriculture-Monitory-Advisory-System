"""
Task 1: Set up Google Earth Engine (GEE) with Python API and verify connection.

Run this script once to authenticate your Google account with Earth Engine
and verify that the Haldia study area loads correctly.
"""

import os
import ee
import geemap

from config import (
    STUDY_AREA_NAME,
    CENTER_LAT,
    CENTER_LON,
    BUFFER_KM,
    OUTPUT_DIR,
    init_gee,
    get_study_area,
)


def main():
    print("=== Task 1: Google Earth Engine Setup & Verification ===")

    # 1. Connect to Google Earth Engine
    init_gee()
    print("Connected to Google Earth Engine successfully!")

    # 2. Build the study area geometry from config.py
    study_area = get_study_area()

    # 3. Ask GEE to compute the area in square kilometres (a real server-side test)
    area_sq_km = study_area.area(maxError=10).divide(1e6).getInfo()

    print(f"Study Area : {STUDY_AREA_NAME}")
    print(f"Centre     : {CENTER_LAT} N, {CENTER_LON} E")
    print(f"Buffer     : {BUFFER_KM} km")
    print(f"Total Area : {area_sq_km:.2f} sq km")

    # 4. Create an interactive map and save it as an HTML file you can open in any browser
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    map_path = os.path.join(OUTPUT_DIR, "01_study_area_map.html")

    m = geemap.Map(center=[CENTER_LAT, CENTER_LON], zoom=11)
    m.addLayer(study_area, {"color": "blue"}, f"{STUDY_AREA_NAME} ({BUFFER_KM} km)")
    m.to_html(map_path)

    print(f"Saved interactive study area map to: {map_path}")


if __name__ == "__main__":
    main()
