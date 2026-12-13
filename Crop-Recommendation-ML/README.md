# Crop Recommendation ML Pipeline & Sensor-Based Prediction Backend

Module documentation for the **Crop Recommendation ML**, **Sensor-Based FastAPI Backend**, and **IoT-to-Backend Software Integration** component of the final-year project **"Satellite-Integrated IoT Smart Farming Advisory"**.

> **Module Scope:**  
> This README covers only the `Crop-Recommendation-ML/` module (ML pipeline, FastAPI backend, SQLite sensor storage, ESP32 firmware template, and Python IoT simulator). Geospatial modeling outputs in `GeoSpatial Data modelling/outputs/` are consumed strictly read-only.

---

## 1. Project Overview & Objectives

This module connects field IoT telemetry and environmental inputs with a trained machine learning classifier to provide ranked crop recommendations and structured advisory context:

1. **Crop Recommendation ML Pipeline (`ML/`):** Validates soil/weather data, prevents train/test leakage, compares four classification algorithms using 5-fold stratified cross-validation, persists the best model (`Random Forest`), and serves Top-3 crop predictions with model probabilities.
2. **Sensor-Based FastAPI Backend (`Backend/`):** Ingests ESP32 telemetry into SQLite, exposes direct and sensor-backed ML prediction endpoints, and serves read-only regional geospatial context.
3. **IoT-to-Backend Software Integration (`IoT/`):** Provides an Arduino C++ ESP32 firmware template (`esp32_sensor_node.ino`, `config.h`) and a Python synthetic data simulator (`sensor_simulator.py`) matching the backend JSON contract.

---

## 2. Implemented Module Features

- Leakage-free dataset inspection, outlier diagnostics (preserving valid agricultural tail values), and Scikit-learn preprocessing (`ML/preprocessing.py`).
- Stratified 5-fold CV hyperparameter tuning and comparison across **Random Forest**, **Support Vector Machine (SVM)**, **Decision Tree**, and **K-Nearest Neighbors (KNN)** (`ML/train.py`, `ML/evaluate.py`).
- Reusable prediction engine returning the most suitable crop and Top-3 recommendations with probabilities, strict input validation, and clear error reporting (`ML/predictor.py`).
- Separate advisory scaffold (`ML/advisory.py`) integrating optional `soil_moisture`, `tds`, `rainfall_mm`, and read-only satellite/runoff context without inventing uncalibrated agronomic thresholds.
- FastAPI REST service (`Backend/app.py`) with 7 endpoints, Pydantic v2 validation (`Backend/schemas.py`), SQLite persistence (`Backend/storage.py`), and configurable CORS (`Backend/config.py`).
- Sensor-to-prediction bridge endpoint (`POST /api/predict/from-latest-sensor`) combining stored SQLite sensor measurements (`N`, `P`, `K`, `temperature`, `humidity`) with explicit `ph` and `rainfall`.
- Configurable ESP32 Arduino C++ template (`IoT/esp32_sensor_node.ino`) and Python synthetic IoT test simulator (`IoT/sensor_simulator.py`).
- Automated `pytest` integration suite (`Tests/test_backend_api.py`).

---

## 3. Folder Structure

```text
Crop-Recommendation-ML/
├── .gitignore                        # Ignores .venv/, __pycache__/, .pytest_cache/, Backend/data/
├── README.md                         # Module documentation (this file)
├── requirements.txt                  # Core ML & plotting dependencies
├── Backend/
│   ├── __init__.py
│   ├── app.py                        # FastAPI app factory, routes, lifespan, validation handlers
│   ├── config.py                     # Settings, artifact/DB/geospatial paths & CORS config
│   ├── requirements.txt              # Backend, ML, HTTPX, and pytest dependencies
│   ├── schemas.py                    # Pydantic v2 request/response schemas & DOMAIN_BOUNDS checks
│   ├── storage.py                    # SQLite repository (sensor_readings table)
│   └── data/                         # Runtime SQLite storage (ignored by git)
├── Dataset/
│   ├── Crop_recommendation.csv       # Atharva Ingle Crop Recommendation Dataset (2,200 rows)
│   └── README.md                     # Dataset source, mirror, license, and schema summary
├── ML/
│   ├── __init__.py
│   ├── PREPROCESSING_REPORT.md       # Detailed feature distribution & IQR outlier report
│   ├── advisory.py                   # Separate advisory scaffold (pending calibrated thresholds)
│   ├── evaluate.py                   # Metrics, confusion matrix, comparison & importance plots
│   ├── predictor.py                  # Reusable CropPredictor inference & validation engine
│   ├── preprocessing.py              # Dataset loader, validation, split, and Scikit-learn pipelines
│   └── train.py                      # 4-model stratified CV training, selection, and export
├── models/
│   ├── best_crop_model.joblib        # Saved best Pipeline (Random Forest)
│   ├── model_metadata.json           # Model parameters, features, classes, CV & test metrics
│   └── preprocessor.joblib           # Saved feature pipeline & LabelEncoder bundle
├── evaluation/
│   ├── best_model_classification_report.txt
│   ├── best_model_evaluation.json
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── model_comparison.csv
│   ├── model_comparison.json
│   └── model_comparison.png
├── IoT/
│   ├── README.md                     # ESP32 firmware setup & upload guide
│   ├── SIMULATOR_README.md           # Python simulator guide
│   ├── config.h                      # Placeholder Wi-Fi, backend host, and unconfigured GPIO pins
│   ├── esp32_sensor_node.ino         # Configurable ESP32 Arduino C++ sensor node template
│   └── sensor_simulator.py           # Synthetic ESP32 HTTP POST test simulator
└── Tests/
    ├── __init__.py
    └── test_backend_api.py           # End-to-end FastAPI, SQLite, ML & geospatial pytest suite
```

---

## 4. Dataset Information & Source Attribution

- **File:** `Dataset/Crop_recommendation.csv` (unmodified)
- **Original Source:** Atharva Ingle — *Crop Recommendation Dataset* (`https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset`)
- **License:** Apache License 2.0
- **Mirror Used for Retrieval:** `https://raw.githubusercontent.com/gabbygab1233/Crop-Recommender/master/Crop_recommendation.csv`
- **Size & Balance:** `2,200` rows × `8` columns, `0` missing values, `0` exact duplicate rows, and **`22` balanced crop classes** (`100` samples per crop).
- **Columns:**
  - **7 Input Features:** `N` (`int64`), `P` (`int64`), `K` (`int64`), `temperature` (`float64`), `humidity` (`float64`), `ph` (`float64`), `rainfall` (`float64`)
  - **Target:** `label` (`str`)

See [Dataset/README.md](Dataset/README.md) for the full crop class list.

---

## 5. ML Preprocessing & Training Workflow

### Preprocessing (`ML/preprocessing.py`)
- **Leakage Prevention:** Performs an 80/20 stratified `train_test_split` (`random_state=42`) into `1,760` training rows (`80`/class) and `440` untouched test rows (`20`/class) **before** fitting any imputer, scaler, or `LabelEncoder`.
- **Outlier Strategy:** `1.5 × IQR` diagnostics flagged tail values (`P`: `138`, `K`: `200`, `temperature`: `86`, `humidity`: `30`, `ph`: `57`, `rainfall`: `100`), all with **`0` domain-bound violations**. Valid biological extremes (e.g., `grapes` and `apple` accounting for all `200` high-`K` rows) are intentionally retained. See [ML/PREPROCESSING_REPORT.md](ML/PREPROCESSING_REPORT.md).
- **Algorithm-Specific Pipelines:** `SimpleImputer(strategy="median")` paired with `"none"` scaling for tree models (`Random Forest`, `Decision Tree`) and `"standard"` (`StandardScaler`) for distance/margin models (`KNN`, `SVM`).

### Training & Selection (`ML/train.py`, `ML/evaluate.py`)
- Tunes all 4 classifiers strictly on the `1,760`-row training split using `GridSearchCV` with 5-fold `StratifiedKFold` (`random_state=42`).
- Selects the winning model strictly from **5-fold Stratified CV accuracy / macro F1** (never using the test split for selection or tuning), then evaluates once on the untouched `440`-row test set.

---

## 6. Model Comparison & Random Forest Evaluation Results

Results from `evaluation/model_comparison.csv` (`1,760` train / `440` untouched test):

| Model | Preprocessing | Best Tuned Parameters | 5-Fold CV Accuracy | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | `none` | `n_estimators=200`, `max_depth=None`, `min_samples_split=5` | **`0.9960`** (`±0.0050`) | **`0.9955`** | **`0.9957`** | **`0.9955`** | **`0.9955`** |
| **Support Vector Machine** | `standard` | `kernel='linear'`, `C=10.0`, `gamma='scale'` | `0.9858` (`±0.0018`) | `0.9886` | `0.9897` | `0.9886` | `0.9886` |
| **Decision Tree** | `none` | `criterion='gini'`, `max_depth=None`, `min_samples_split=5` | `0.9858` (`±0.0067`) | `0.9795` | `0.9806` | `0.9795` | `0.9794` |
| **K-Nearest Neighbors** | `standard` | `n_neighbors=5`, `weights='distance'`, `p=1` | `0.9756` (`±0.0110`) | `0.9818` | `0.9823` | `0.9818` | `0.9817` |

- **Selected Model:** **Random Forest** (`438 / 440` test samples classified accurately; `99.55%` test accuracy; weighted F1 `0.9955`).
- **Saved Artifacts (`models/`):** `best_crop_model.joblib`, `preprocessor.joblib`, `model_metadata.json`.
- **Saved Reports & Charts (`evaluation/`):** `model_comparison.csv`, `model_comparison.json`, `model_comparison.png`, `best_model_classification_report.txt`, `best_model_evaluation.json`, `confusion_matrix.png`, `feature_importance.png`.

---

## 7. Prediction Functionality & Top-3 Recommendations

`CropPredictor` in `ML/predictor.py`:
- Loads `models/best_crop_model.joblib`, `models/preprocessor.joblib`, and `models/model_metadata.json`.
- **Strictly requires all 7 ML features:** `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`.
- Enforces `DOMAIN_BOUNDS` (`N`: `0–300`, `P`: `0–300`, `K`: `0–400`, `temperature`: `-10–60`, `humidity`: `0–100`, `ph`: `0–14`, `rainfall`: `0–1000`) and rejects missing keys, `None`, booleans, non-numeric strings, `NaN`, and `±inf` via `CropPredictionInputError`.
- Applies the training `feature_pipeline` and returns the top-ranked crop, confidence score, and **Top-3 crop recommendations** (`top_k=3` by default, configurable `1..22`) with model probabilities.

---

## 8. Advisory System & Current Limitations

Implemented separately in `ML/advisory.py`:
- Accepts optional `AdvisoryContext` (`soil_moisture`, `tds`, `rainfall_mm`, `ph_source`, and optional read-only regional satellite/runoff metrics loaded via `load_latest_geospatial_context()`).
- **Important Limitations:**
  - `soil_moisture` and `tds` are **not** ML prediction features; they are stored and passed solely for advisory context.
  - **No agricultural thresholds are invented.** Unless calibrated thresholds (`AdvisoryThresholds`) are explicitly supplied by the caller, `generate_advisory()` returns `"status": "pending_domain_thresholds"` with observed context and notes.
  - Any `era5_runoff_proxy_mm` value read from `GeoSpatial Data modelling/outputs/` is an **ERA5-Land reanalysis model proxy, not measured river discharge** from a physical gauge station.

---

## 9. FastAPI Backend Overview & Endpoint References

Implemented in `Backend/app.py` (`create_app()`), configured via `Backend/config.py`, and validated by `Backend/schemas.py`:

| Method & Endpoint | Purpose | Key Input / Output Notes |
| :--- | :--- | :--- |
| `GET /api/health` | Backend, ML & geospatial readiness | Reports `status`, `model_loaded`, `model_name`, `preprocessor_loaded`, `database_ready`, `geospatial_summary_available`, `water_map_available`, `ph_required_for_prediction`, and `hardware_limitations` |
| `POST /api/sensors/ingest` | Ingest ESP32 telemetry | Validates JSON (`device_id` + ≥1 measurement; accepts `N`/`P`/`K` or `nitrogen`/`phosphorus`/`potassium`, `temperature`, `humidity`, `soil_moisture`, `tds`, optional `ph`, optional `rainfall`; `extra="forbid"`); returns `201 Created` |
| `GET /api/sensors/latest` | Retrieve latest sensor reading | Optional `?device_id=...` query parameter; returns `404` if no matching reading exists |
| `POST /api/predict` | Direct 7-feature crop prediction | Requires all 7 ML features (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`), optional `top_k` (`1..22`) and `advisory_context`; returns Top-`k` crops & probabilities |
| `POST /api/predict/from-latest-sensor` | Sensor-backed crop prediction | Reads latest SQLite reading (optionally filtered by `device_id`), validates `N/P/K/temperature/humidity` are non-`NULL`, merges with required `ph` & `rainfall`, calls `CropPredictor`, returns Top-`k` crops + `source_sensor_reading` traceability + advisory |
| `GET /api/geospatial/summary` | Read-only monthly satellite summary | Reads `07_monthly_geospatial_summary.csv` (optional `?limit=1..500`), converts `NaN` to JSON `null`, includes `runoff_proxy_disclaimer` |
| `GET /api/geospatial/water-map` | Read-only Haldia water polygons | Serves `07_haldia_water_map.geojson` with `application/geo+json` |

### Environment Variables (`Backend/config.py`)
- `AGRO_DATABASE_PATH` (default: `Backend/data/sensor_readings.db`)
- `AGRO_MODEL_PATH` (default: `models/best_crop_model.joblib`)
- `AGRO_PREPROCESSOR_PATH` (default: `models/preprocessor.joblib`)
- `AGRO_METADATA_PATH` (default: `models/model_metadata.json`)
- `AGRO_GEOSPATIAL_DIR` (default: `../GeoSpatial Data modelling/outputs`)
- `AGRO_CORS_ORIGINS` (comma-separated origins; defaults to localhost ports `3000`, `5173`, `8000` on `localhost` and `127.0.0.1`)

---

## 10. SQLite Sensor Ingestion & Retrieval (`Backend/storage.py`)

- `SensorStorage` manages the `sensor_readings` table (`id`, `device_id`, `recorded_at`, `received_at`, `nitrogen`, `phosphorus`, `potassium`, `temperature`, `humidity`, `soil_moisture`, `tds`, `ph`, `rainfall`) with descending indexes on `(received_at, id)` and `(device_id, id)`.
- Server assigns UTC `received_at` (`datetime.now(timezone.utc).isoformat()`) on every insert.
- Missing optional fields (such as `ph` and `rainfall` from ESP32 nodes) are stored strictly as SQL `NULL` and never fabricated. When `ph` is `NULL`, `hardware_notes` explicitly states that `ph` must still be supplied on `/api/predict` (and `/api/predict/from-latest-sensor`).

---

## 11. Sensor-to-Prediction Integration Workflow

```text
ESP32 / Simulator ──POST /api/sensors/ingest──▶ SQLite (sensor_readings)
                                                        │
User / Client (ph + rainfall)                           ▼
        └──────────POST /api/predict/from-latest-sensor─┤
                        │                               │
                        ├─ 404 if no reading found      │
                        ├─ 422 if N/P/K/temp/hum NULL   │
                        ├─ 422 if ph/rainfall invalid   │
                        ▼                               │
             CropPredictor (7 features)                 │
             + AdvisoryContext (soil_moisture, tds,     │
               rainfall, ph_source, optional geospatial)│
                        │                               │
                        ▼                               ▼
          Top-k crops + probabilities + source_sensor_reading + advisory
```

---

## 12. ESP32 Firmware Template Setup (`IoT/`)

- Files: `IoT/esp32_sensor_node.ino`, `IoT/config.h`, and [IoT/README.md](IoT/README.md).
- Required Arduino libraries: **ESP32 Board Support Package** (`WiFi.h`, `HTTPClient.h`), **ArduinoJson** (`>= 7.0.0`), **DHT sensor library** (`DHT.h`) + **Adafruit Unified Sensor**.
- **Template Status:**
  - `connectToWiFi()`, pin-gated `readDHT22()`, `buildSensorJsonPayload()`, and `postSensorPayload()` (to `POST /api/sensors/ingest`) are implemented.
  - `readSoilMoisture()`, `readNPK()`, and `readTDS()` are **`TODO` placeholders** returning `false` while unconfigured.
  - All GPIO pins in `IoT/config.h` default to `SENSOR_PIN_UNCONFIGURED` (`-1`), `NPK_SENSOR_ENABLED` defaults to `0`, and Wi-Fi/backend values are placeholders (`"YOUR_WIFI_SSID"`, `"YOUR_WIFI_PASSWORD"`, `"YOUR_BACKEND_HOST_IP"`).
  - Unconfigured sensors are omitted from outgoing JSON payloads so no fabricated readings are sent.
  - **Not physically compiled or tested on hardware.**

---

## 13. Python IoT Simulator Setup & Execution (`IoT/`)

- Files: `IoT/sensor_simulator.py` and [IoT/SIMULATOR_README.md](IoT/SIMULATOR_README.md).
- Generates **explicitly labelled synthetic (`SIMULATED-`)** payloads (`temperature`, `humidity`, `N`, `P`, `K`, `soil_moisture`, `tds`, `recorded_at`) and posts them to `POST /api/sensors/ingest` using `httpx.Client(trust_env=False)`.
- Intentionally omits `ph` and `rainfall` and never triggers `/api/predict`.

Example commands (from `Crop-Recommendation-ML/`):
```powershell
# Single simulated reading
.\.venv\Scripts\python.exe IoT\sensor_simulator.py --count 1 --seed 1

# Multiple readings with custom interval and target URL
.\.venv\Scripts\python.exe IoT\sensor_simulator.py --base-url http://127.0.0.1:8000 --count 5 --interval 2.0 --seed 42
```

---

## 14. Python Environment Setup & Dependency Installation

Two requirement files exist in `Crop-Recommendation-ML/`:
- `requirements.txt` — core ML & visualization (`pandas`, `scikit-learn`, `joblib`, `matplotlib`).
- `Backend/requirements.txt` — FastAPI, Uvicorn, Pydantic, ML runtime, `httpx`, and `pytest` (`fastapi`, `uvicorn[standard]`, `pydantic`, `pandas`, `scikit-learn`, `joblib`, `httpx`, `pytest`).

To create a virtual environment and install all runtime, backend, training, and test dependencies from `Crop-Recommendation-ML/`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r Backend\requirements.txt -r requirements.txt
```

---

## 15. Commands to Run Pipeline, Backend & Automated Tests

Run all commands from `Crop-Recommendation-ML/`:

```powershell
# 1. Verify dataset preprocessing pipeline
.\.venv\Scripts\python.exe ML\preprocessing.py

# 2. (Optional) Re-run model training & comparison
.\.venv\Scripts\python.exe ML\train.py

# 3. Evaluate saved model on untouched test split
.\.venv\Scripts\python.exe ML\evaluate.py

# 4. Run predictor & advisory verification samples
.\.venv\Scripts\python.exe ML\predictor.py

# 5. Start the FastAPI backend server
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --host 127.0.0.1 --port 8000

# 6. Run the automated pytest suite
.\.venv\Scripts\python.exe -m pytest -v Tests\test_backend_api.py
```

---

## 16. Verification Results

- **Automated Backend & Integration Suite (`pytest -v Tests\test_backend_api.py`):** **`12 / 12` tests passed**:
  - `test_health_endpoint` — PASSED
  - `test_cors_headers` — PASSED
  - `test_sensor_ingest_and_latest_sqlite_roundtrip` — PASSED
  - `test_sensor_ingest_invalid_payloads` — PASSED
  - `test_predict_endpoint_valid_samples_and_advisory` — PASSED
  - `test_predict_endpoint_invalid_and_missing_ph` — PASSED
  - `test_geospatial_summary_and_water_map` — PASSED
  - `test_missing_geospatial_files_return_404` — PASSED
  - `test_predict_from_latest_sensor_404_when_no_reading` — PASSED
  - `test_predict_from_latest_sensor_422_missing_stored_fields` — PASSED
  - `test_predict_from_latest_sensor_422_invalid_request_inputs` — PASSED
  - `test_predict_from_latest_sensor_simulator_and_device_filtering` — PASSED
- **Standalone ML Checks:** `ML\preprocessing.py`, `ML\evaluate.py` (`0.9955` test accuracy), and `ML\predictor.py` all executed cleanly.
- **Live Server + Simulator Check:** Verified against Uvicorn (`POST /api/sensors/ingest`, `GET /api/sensors/latest`, `POST /api/predict/from-latest-sensor`, `POST /api/predict`, `GET /api/geospatial/summary`, `GET /api/geospatial/water-map`).

---

## 17. Known Limitations & Future Hardware Integration Requirements

1. **No Physical Hardware Tested:** No physical ESP32 board or sensors were connected; `IoT/esp32_sensor_node.ino` is an uncompiled template.
2. **Unconfirmed Hardware Details Needed Before Flashing:**
   - Exact ESP32 board model and sensor hardware models.
   - Verified GPIO / ADC1 pin assignments.
   - NPK communication protocol (e.g., interface, pins, register map, scaling).
   - Soil moisture and TDS measurement units and calibration curves.
   - Real Wi-Fi SSID/password and host LAN IP in `IoT/config.h`.
3. **Mandatory `ph` and `rainfall` for ML Prediction:** The ESP32 template does not provide `ph` or `rainfall`, and missing values are never fabricated. Both must be supplied explicitly on `POST /api/predict` and `POST /api/predict/from-latest-sensor` until verified data sources are integrated.
4. **Advisory Calibration Pending:** `soil_moisture` and `tds` are not ML inputs, and advisory threshold checks remain unconfigured (`"pending_domain_thresholds"`) until calibrated agronomic ranges are provided.
5. **Runoff Proxy Disclaimer:** Regional `era5_runoff_proxy_mm` values served from geospatial outputs are ERA5-Land reanalysis model proxies, not measured river discharge.
