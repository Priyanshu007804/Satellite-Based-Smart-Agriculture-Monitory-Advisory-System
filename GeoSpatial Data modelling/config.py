"""
Project configuration for Satellite-Integrated IoT Smart Farming Advisory
(Geospatial data modelling, water mapping, and rainfall-runoff modelling).

Edit STUDY_AREA settings below to change the region of interest across all scripts.
"""

import os
import ee


def _load_dotenv():
    """Load key=value pairs from .env in this folder if it exists."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_dotenv()

# --- Editable Study Area (Haldia, Purba Medinipur, West Bengal) ---
STUDY_AREA_NAME = "Haldia, Purba Medinipur, West Bengal"
CENTER_LAT = 22.06
CENTER_LON = 88.07
BUFFER_KM = 10  # Radius around the centre point in kilometres

# --- Google Earth Engine Cloud Project ID ---
# Set GEE_PROJECT_ID in .env, or it defaults to your project shown in Code Editor.
GEE_PROJECT_ID = os.environ.get("GEE_PROJECT_ID", "geo-spatial-data-modelling")

# --- Output folder for GeoJSON, CSV, and charts ---
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

# Minimal scopes: avoids Google blocking the app for requesting Google Drive access
GEE_SCOPES = [
    "https://www.googleapis.com/auth/earthengine",
    "https://www.googleapis.com/auth/cloud-platform",
]


def init_gee():
    """
    Initialize Google Earth Engine.
    If credentials are missing, authenticates with Earth Engine scopes only
    (no Google Drive scope, which avoids the 'This app is blocked' error).
    """
    try:
        ee.Initialize(project=GEE_PROJECT_ID)
    except Exception:
        print("GEE is not initialized yet. Starting authentication...")
        ee.Authenticate(auth_mode="localhost", scopes=GEE_SCOPES)
        ee.Initialize(project=GEE_PROJECT_ID)


def get_study_area():
    """
    Returns the study area as an Earth Engine Geometry (circle buffer around centre).
    Make sure init_gee() has been called before calling this function.
    """
    center_point = ee.Geometry.Point([CENTER_LON, CENTER_LAT])
    study_area = center_point.buffer(BUFFER_KM * 1000)  # buffer takes metres
    return study_area
