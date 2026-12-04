# Geospatial Data Modelling, Water Mapping & Rainfall-Runoff Baselines

Part of the final-year ECE project **"Satellite-Integrated IoT Smart Farming Advisory"**.

While field IoT nodes (ESP32 + DHT22 + soil moisture + NPK + TDS) measure conditions at a single farm point, this module provides **area-wide satellite context**—surface water mapping, 3-year water availability trends, rainfall-runoff baselines, and web-ready exports (`GeoJSON` and `CSV`)—for **Haldia, Purba Medinipur, West Bengal** (`22.06 N, 88.07 E`, `10 km` buffer, `310.41 sq km`).

> **Important Scientific Note:**  
> All runoff targets (`era5_runoff_proxy_mm`) in this repository use **ERA5-Land `runoff_sum`**, which is a **reanalysis model PROXY, not measured river discharge** from a physical gauge station.

---

## Folder Structure

```text
GeoSpatial Data modelling/
├── config.py                         # Editable study area, .env loader & GEE init
├── 01_gee_setup.py                   # Task 1: GEE auth & study area verification
├── 02_sentinel2_water.py             # Task 2: Sentinel-2 cloud-masked NDWI & MNDWI
├── 03_sentinel1_water.py             # Task 3: Sentinel-1 SAR water mask vs NDWI
├── 04_monthly_water_timeseries.py    # Task 4: 3-year monthly water area time series
├── 05_rainfall_runoff.py             # Task 5: CHIRPS rainfall vs ERA5-Land runoff proxy
├── 06_rainfall_runoff_models.py      # Task 6: SCS-CN & Random Forest baselines
├── 07_export_outputs.py              # Task 7: Export GeoJSON & master monthly CSV
├── .gitignore                        # Ignores .env, __pycache__, *.pyc, .venv
└── outputs/                          # Generated maps (.html), charts (.png), CSVs & GeoJSONs
```

---

## Setup & Authentication

1. **Install Python dependencies:**
   ```powershell
   pip install earthengine-api geemap pandas scikit-learn matplotlib
   ```
2. **Configure your Google Earth Engine Cloud Project:**  
   Create a `.env` file in this folder (already ignored by `.gitignore`) with your GEE Cloud Project ID:
   ```env
   GEE_PROJECT_ID=your-gee-project-id
   ```
   *(To change the study area, edit `CENTER_LAT`, `CENTER_LON`, and `BUFFER_KM` in `config.py`.)*
3. **Authenticate & verify:**
   ```powershell
   python 01_gee_setup.py
   ```
   `config.py` uses Earth Engine-only OAuth scopes (`earthengine` + `cloud-platform`) without requesting Google Drive access, which avoids `"This app is blocked"` OAuth errors on local setups.

---

## Pipeline Walkthrough & Observed Results

### 1. Study Area Setup (`01_gee_setup.py`)
- **Why this step?** Before downloading or processing any satellite imagery, we need a verified cloud connection to Google Earth Engine and a single, reusable study-area boundary (`config.py`) so every script analyzes the exact same `310.41 sq km` region around Haldia.
- Builds a `10 km` circular buffer around `(22.06 N, 88.07 E)` on Google Earth Engine.
- Verified total area: **`310.41 sq km`**.
- Output: `outputs/01_study_area_map.html`

### 2. Sentinel-2 Optical Water Mapping (`02_sentinel2_water.py`)
- **Why this step?** To locate surface water bodies (rivers, canals, ponds, aquaculture) around farms at high resolution (`10 m`), we need cloud-free optical composites and water indices (`NDWI` and `MNDWI`) that separate water from vegetation and Haldia's urban/port areas.
- **Dataset:** `COPERNICUS/S2_SR_HARMONIZED` (`2025-12-01` to `2026-12-01`, `< 30%` scene cloud cover → **`94` scenes**).
- **Cloud Masking:** Uses the `QA60` band (Bit 10 opaque clouds, Bit 11 cirrus) and scales bands by `0.0001`.
- **Indices (`> 0.0` threshold):**
  - **NDWI** = `(Green - NIR) / (Green + NIR)` (`B3`, `B8`) → **`59.72 sq km`**
  - **MNDWI** = `(Green - SWIR1) / (Green + SWIR1)` (`B3`, `B11`) → **`66.69 sq km`** *(better separation from urban/port surfaces in Haldia)*.
- Output: `outputs/02_sentinel2_water_map.html`

### 3. Sentinel-1 SAR Water Mask vs. NDWI (`03_sentinel1_water.py`)
- **Why this step?** Optical satellites (Sentinel-2) cannot see through clouds—a major problem during West Bengal's monsoon. Sentinel-1 uses radar (`SAR`) that penetrates clouds day and night, and comparing it against `NDWI` validates how reliable radar water detection is.
- **Dataset:** `COPERNICUS/S1_GRD` (`IW` mode, `VV` polarization, **`57` scenes**, `2025-12-01` to `2026-12-01`).
- **Method:** Applies a `30 m` `focal_mean` speckle filter and classifies calm water where radar backscatter `VV < -16.0 dB` (mirror-like specular reflection).
- **Pixel-by-Pixel Comparison with Sentinel-2 NDWI:**
  - SAR Water Area: **`56.79 sq km`** | NDWI Water Area: **`59.72 sq km`**
  - Overlap (Both Agree): **`53.22 sq km`**
  - SAR-only: **`3.57 sq km`** | NDWI-only: **`6.50 sq km`**
  - **IoU:** **`0.841`** | **Overall Pixel Agreement:** **`96.75%`**
- Output: `outputs/03_s1_vs_ndwi_map.html`

### 4. 3-Year Monthly Water Area Time Series (`04_monthly_water_timeseries.py`)
- **Why this step?** A single static water map doesn't show seasonal scarcity or monsoon flooding. Tracking surface water month-by-month over 3 years gives the farming advisory system historical context on dry vs. wet periods.
- **Window:** `36` months (`2023-12` to `2026-11`) at `20 m` scale, fetched in batches of 6 months.
- **Observed Results:**
  - **Sentinel-1 SAR:** Valid in **`36 / 36` months** (`48.31` – `82.26 sq km`, mean **`56.92 sq km`**) — reliable even during heavy monsoon cloud cover.
  - **Sentinel-2 MNDWI:** Valid in **`32 / 36` months** (`34.22` – `140.92 sq km`, mean **`78.16 sq km`**) — 4 monsoon months had no scenes below `60%` cloud cover.
- Outputs: `outputs/04_monthly_water_area.csv`, `outputs/04_monthly_water_area.png`

### 5. CHIRPS Rainfall vs. ERA5-Land Runoff Proxy (`05_rainfall_runoff.py`)
- **Why this step?** Surface water depends on how much rain falls and how much runs off the land. Since there is no local river gauge dataset here, we pair satellite rainfall (`CHIRPS`) with `ERA5-Land` runoff (as a **modelled PROXY**) to build a 3-year daily dataset for runoff modelling.
- **Rainfall:** `UCSB-CHG/CHIRPS/DAILY` (`precipitation` in `mm/day`).
- **Runoff (PROXY):** `ECMWF/ERA5_LAND/DAILY_AGGR` (`runoff_sum` converted from `m/day` to `mm/day`).
- **Observed Results (`2023-10-01` to `2026-09-30`, `1,096` days):**
  - Mean daily rainfall: **`5.48 mm/day`** (Max: `104.63 mm/day`)
  - Mean daily runoff (proxy): **`3.00 mm/day`** (Max: `71.05 mm/day`)
- Outputs: `outputs/05_daily_rainfall_runoff.csv`, `outputs/05_monthly_rainfall_runoff.csv`, `outputs/05_rainfall_vs_runoff.png`

### 6. Rainfall-Runoff Baselines (`06_rainfall_runoff_models.py`)
- **Why this step?** Before jumping to deep learning (`LSTM`) in the 8th semester, we need simple, interpretable baselines—one classical hydrology formula (`SCS-CN`) and one tabular ML model (`Random Forest`)—to measure how well recent rainfall predicts runoff and establish a benchmark (`R2` and `RMSE`).
- **Chronological Split (`1,083` usable days):**
  - Training: first `80%` (`866` days: `2023-10-14` to `2026-02-25`)
  - Testing: last `20%` (`217` unseen future days: `2026-02-26` to `2026-09-30`)
- **Features:** `rainfall_mm`, `rain_lag1`, `rain_lag2`, `rain_roll3`, `rain_roll7`, `rain_roll14`, `month`.
- **Test-Set Comparison:**
  - **SCS-CN (best `CN = 83`):** $R^2 = -0.087$, $\text{RMSE} = 8.277\text{ mm/day}$
  - **Random Forest (`200` trees, `max_depth=10`):** $R^2 = 0.189$, $\text{RMSE} = 7.147\text{ mm/day}$
  - Top Random Forest features: `rain_roll3` (`32.8%`), `rain_roll14` (`19.3%`), `rain_roll7` (`19.1%`), `rainfall_mm` (`14.0%`).
- Outputs: `outputs/06_runoff_model_predictions.csv`, `outputs/06_runoff_model_comparison.png`

### 7. Teammate-Ready Exports (`07_export_outputs.py`)
- **Why this step?** Earth Engine rasters and separate script CSVs aren't directly consumable by a web app. Converting the water mask to lightweight `GeoJSON` polygons and merging the monthly series into one master `CSV` lets the frontend and backend/crop-ML teams plug the outputs straight into the dashboard.
- Vectorizes Sentinel-2 MNDWI water pixels at `30 m` scale, removes `< 0.01 sq km` speckles, and merges monthly datasets:
  - `outputs/07_haldia_water_map.geojson` (**`219` polygons**, `480.7 KB`)
  - `outputs/07_haldia_study_area.geojson` (`10 km` study area boundary)
  - `outputs/07_monthly_geospatial_summary.csv` (**`38` rows** combining water area, rainfall, and runoff proxy)

---

## How Teammates Should Consume These Outputs

| Team / Role | Recommended Files | Usage |
| :--- | :--- | :--- |
| **Frontend & Dashboard** | `07_haldia_water_map.geojson`, `07_haldia_study_area.geojson`, `07_monthly_geospatial_summary.csv` | Render water polygons in Leaflet/Mapbox and plot monthly water/rainfall trends |
| **Crop ML & Backend** | `05_daily_rainfall_runoff.csv`, `06_runoff_model_predictions.csv` | Combine regional rainfall/runoff context with live ESP32 soil & weather data |
| **Demo & Slides** | `01_*.html`, `02_*.html`, `03_*.html`, `04_*.png`, `05_*.png`, `06_*.png` | Interactive maps and result plots |

---

## Future Scope (8th Semester)
- **U-Net** deep learning segmentation for higher-accuracy water/flood mapping.
- **LSTM** sequence model combining multi-day satellite rainfall with real-time IoT soil moisture & weather telemetry.
