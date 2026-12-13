# Sensor-Based FastAPI Backend (`Crop-Recommendation-ML/Backend`)

REST API backend for the **Crop Recommendation ML Pipeline**, **SQLite Sensor Telemetry Storage**, and **IoT-to-Backend Integration** in the **"Satellite-Integrated IoT Smart Farming Advisory"** project.

> **Module Ownership Note:**  
> This backend belongs to the `Crop-Recommendation-ML` module. The geospatial endpoints (`GET /api/geospatial/summary` and `GET /api/geospatial/water-map`) and optional geospatial advisory context only **read** existing static outputs from `GeoSpatial Data modelling/outputs/`—geospatial modelling itself is owned by a separate teammate module.

---

## 1. Backend Overview & Architecture

The backend is organized into four focused modules inside `Crop-Recommendation-ML/Backend/`:

- **`Backend/config.py`:** Defines `Settings` and `get_settings()` with environment-overridable paths (`AGRO_*`) for ML artifacts, SQLite storage, read-only geospatial outputs, and CORS origins.
- **`Backend/schemas.py`:** Defines Pydantic v2 request/response models (`SensorIngestRequest`, `SensorReadingResponse`, `PredictRequest`, `PredictResponse`, `PredictFromSensorRequest`, `PredictFromSensorResponse`, `HealthResponse`, `GeospatialSummaryResponse`) with strict type/range checks and `DOMAIN_BOUNDS` imported from `ML/preprocessing.py`.
- **`Backend/storage.py`:** Implements `SensorStorage`, a SQLite persistence repository managing the `sensor_readings` table.
- **`Backend/app.py`:** Implements `create_app()` and module-level `app`:
  - Initializes `SensorStorage` and loads `CropPredictor` (`ML/predictor.py`) once at startup via FastAPI `lifespan`.
  - Configures `CORSMiddleware`.
  - Registers a `RequestValidationError` handler (`_sanitize_validation_errors`) so non-finite JSON inputs (`NaN`, `Infinity`) return clean `422` JSON responses without serialization errors.
  - Exposes all 7 REST API endpoints under `/api/*` (plus interactive Swagger UI at `/docs`).

---

## 2. Installation & Startup Instructions

From `Crop-Recommendation-ML/`:

### Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r Backend\requirements.txt
```

*(Install `-r requirements.txt` as well if you also need `matplotlib` for `ML/train.py` or `ML/evaluate.py`.)*

### Start the FastAPI Server
```powershell
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --host 127.0.0.1 --port 8000
```

For LAN access from an ESP32 node on the same Wi-Fi network:
```powershell
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --host 0.0.0.0 --port 8000
```

---

## 3. Environment Variables (`Backend/config.py`)

| Variable | Default Value | Purpose |
| :--- | :--- | :--- |
| `AGRO_DATABASE_PATH` | `Crop-Recommendation-ML/Backend/data/sensor_readings.db` | SQLite database file path |
| `AGRO_MODEL_PATH` | `Crop-Recommendation-ML/models/best_crop_model.joblib` | Saved trained classifier pipeline |
| `AGRO_PREPROCESSOR_PATH` | `Crop-Recommendation-ML/models/preprocessor.joblib` | Saved feature pipeline & `LabelEncoder` bundle |
| `AGRO_METADATA_PATH` | `Crop-Recommendation-ML/models/model_metadata.json` | Model metadata JSON |
| `AGRO_GEOSPATIAL_DIR` | `../GeoSpatial Data modelling/outputs` | Read-only directory containing `07_monthly_geospatial_summary.csv`, `07_haldia_water_map.geojson`, and `05_daily_rainfall_runoff.csv` |
| `AGRO_CORS_ORIGINS` | `http://localhost:3000, http://localhost:5173, http://localhost:8000, http://127.0.0.1:3000, http://127.0.0.1:5173, http://127.0.0.1:8000` | Comma-separated allowed CORS origins |

---

## 4. Pydantic Input Validation (`Backend/schemas.py`)

All request models use `ConfigDict(extra="forbid")` (unknown JSON keys are rejected with `422`) and custom validators:

- **`StrictFiniteFloat` / `OptionalFiniteFloat` (`_validate_strict_finite_float`):** Rejects booleans (`True`/`False`), non-numeric strings, `NaN`, and `±Infinity` before Pydantic float coercion.
- **`StrictInt` (`_validate_strict_int`):** Used on `PredictFromSensorRequest.top_k` to reject booleans and non-integers (`PredictRequest.top_k` uses standard `int` constrained to `1..22`).
- **`DOMAIN_BOUNDS` (from `ML/preprocessing.py`):**
  - `N`: `0.0 – 300.0`
  - `P`: `0.0 – 300.0`
  - `K`: `0.0 – 400.0`
  - `temperature`: `-10.0 – 60.0`
  - `humidity`: `0.0 – 100.0`
  - `ph`: `0.0 – 14.0`
  - `rainfall`: `0.0 – 1000.0`
- **Additional constraints:** `soil_moisture >= 0.0`, `tds >= 0.0`, `rainfall_mm >= 0.0`, and `N`/`P`/`K` accept aliases `nitrogen`/`phosphorus`/`potassium` via `AliasChoices`.

---

## 5. SQLite Storage & Retrieval (`Backend/storage.py`)

`SensorStorage` persists readings in `sensor_readings`:
- **Columns:** `id` (`PRIMARY KEY AUTOINCREMENT`), `device_id` (`TEXT NOT NULL`), `recorded_at` (`TEXT`, nullable), `received_at` (`TEXT NOT NULL`, server UTC ISO-8601), `nitrogen`, `phosphorus`, `potassium`, `temperature`, `humidity`, `soil_moisture`, `tds`, `ph`, `rainfall` (`REAL`, nullable).
- **Indexes:** `(received_at DESC, id DESC)` and `(device_id, id DESC)`.
- **No Fabrication Rule:** Any omitted optional field (`ph`, `rainfall`, etc.) is stored as SQL `NULL` and returned as `null`. When `ph` is `NULL`, `SensorReadingResponse.hardware_notes` appends:
  `"Soil pH was not provided by this sensor reading; pH must still be supplied explicitly when calling /api/predict."`
- **`get_latest_reading(device_id=None)`:** Queries `ORDER BY id DESC LIMIT 1` (globally or filtered by `device_id.strip()`).

---

## 6. API Endpoint Reference

### 6.1 `GET /api/health`
- **Purpose:** Verify backend readiness, SQLite connectivity, loaded ML artifacts, and read-only geospatial file availability.
- **Request Parameters / Body:** None.
- **Success Response (`200 OK`, `HealthResponse`):**
  - `status`: `"healthy"` (when model, preprocessor, and SQLite DB are ready) or `"degraded"`
  - `model_loaded` (`bool`), `model_name` (`str | null`), `preprocessor_loaded` (`bool`), `database_ready` (`bool`)
  - `geospatial_summary_available` (`bool`), `water_map_available` (`bool`)
  - `ph_required_for_prediction` (`bool`, always `true`)
  - `hardware_limitations` (`list[str]`)

---

### 6.2 `POST /api/sensors/ingest`
- **Purpose:** Validate and store incoming ESP32 / simulator sensor telemetry in SQLite.
- **Request Body (`SensorIngestRequest`):**
  - **Required:** `device_id` (`str`, `1–128` chars, non-blank) + **at least one** measurement field.
  - **Optional:** `recorded_at` (`datetime`), `N` (`nitrogen`), `P` (`phosphorus`), `K` (`potassium`), `temperature`, `humidity`, `soil_moisture`, `tds`, `ph`, `rainfall`.
- **Success Response (`201 Created`, `SensorReadingResponse`):** Returns stored record including assigned `id`, `received_at`, `null` for unprovided fields, and `hardware_notes` if `ph` is `null`.
- **Error Responses:**
  - `422 Unprocessable Content`: Missing/blank `device_id`, zero sensor fields provided, out-of-range values, boolean/non-finite inputs, extra unknown fields, or malformed JSON.

**Illustrative Example (Labeled Synthetic Payload):**
```json
// POST /api/sensors/ingest (Request - synthetic/illustrative values only)
{
  "device_id": "SIMULATED-esp32-node-01",
  "N": 60.0,
  "P": 49.0,
  "K": 44.0,
  "temperature": 20.78,
  "humidity": 84.5,
  "soil_moisture": 42.5,
  "tds": 310.0
}
```
```json
// 201 Created (Response)
{
  "id": 1,
  "device_id": "SIMULATED-esp32-node-01",
  "recorded_at": null,
  "received_at": "2026-12-12T10:06:24.278466+00:00",
  "N": 60.0,
  "P": 49.0,
  "K": 44.0,
  "temperature": 20.78,
  "humidity": 84.5,
  "soil_moisture": 42.5,
  "tds": 310.0,
  "ph": null,
  "rainfall": null,
  "hardware_notes": [
    "Soil pH was not provided by this sensor reading; pH must still be supplied explicitly when calling /api/predict."
  ]
}
```

---

### 6.3 `GET /api/sensors/latest`
- **Purpose:** Retrieve the most recently stored sensor reading from SQLite.
- **Query Parameters:**
  - `device_id` (optional `str`, `1–128` chars) — filters to the latest reading for that device.
- **Success Response (`200 OK`, `SensorReadingResponse`):** Same schema as `POST /api/sensors/ingest`.
- **Error Responses:**
  - `404 Not Found`: No readings stored in SQLite (or none for the requested `device_id`).
  - `422 Unprocessable Content`: Invalid `device_id` query length (e.g., empty string `""`).

---

### 6.4 `POST /api/predict`
- **Purpose:** Run direct crop recommendation inference using all 7 required ML features.
- **Request Body (`PredictRequest`):**
  - **Required (`7` ML features):** `N` (`nitrogen`), `P` (`phosphorus`), `K` (`potassium`), `temperature`, `humidity`, `ph`, `rainfall`.
  - **Optional:** `top_k` (`int`, `1–22`, default `3`), `advisory_context` (`soil_moisture`, `tds`, `rainfall_mm`, `ph_source`, `include_geospatial_context` default `false`).
- **Success Response (`200 OK`, `PredictResponse`):** `recommended_crop`, `confidence`, `top_recommendations` (ranked `1..top_k`), `validated_inputs`, `model_info` (`model_name`, `feature_columns`, `ph_required: true`), and `advisory` (`null` unless `advisory_context` is passed).
- **Error Responses:**
  - `422 Unprocessable Content`: Missing any of the 7 features (including `ph` or `rainfall`), out-of-range/non-finite/boolean inputs, extra fields, or `CropPredictionInputError`.
  - `503 Service Unavailable`: Saved ML model is not loaded.

---

### 6.5 `POST /api/predict/from-latest-sensor`
- **Purpose:** Combine the latest stored SQLite sensor reading (`N`, `P`, `K`, `temperature`, `humidity`) with explicitly provided `ph` and `rainfall` to generate crop recommendations and traceable advisory context.
- **Request Body (`PredictFromSensorRequest`):**
  - **Required:** `ph` (`0.0–14.0`), `rainfall` (`0.0–1000.0`).
  - **Optional:** `device_id` (`str`, `1–128` chars, non-blank), `top_k` (`StrictInt`, `1–22`, default `3`), `ph_source` (`str`, max `128` chars), `include_geospatial_context` (`bool`, default `false`).
- **Workflow:**
  1. Fetches latest reading via `SensorStorage.get_latest_reading(device_id=payload.device_id)`.
  2. Returns `404` if no reading exists.
  3. Verifies `N`, `P`, `K`, `temperature`, and `humidity` are non-`NULL` on that stored reading; returns `422` listing exact missing fields if any are `NULL`.
  4. Combines those 5 stored readings with explicit `payload.ph` and `payload.rainfall` (`soil_moisture` and `tds` are **never** ML features) and calls `CropPredictor.predict()`.
  5. If `soil_moisture`, `tds`, `ph_source`, or `include_geospatial_context=True` are present, attaches `AdvisoryContext`.
- **Success Response (`200 OK`, `PredictFromSensorResponse`):** All `PredictResponse` fields plus `source_sensor_reading` (`id`, `device_id`, `recorded_at`, `received_at`, `soil_moisture`, `tds`).
- **Error Responses:**
  - `404 Not Found`: No stored reading found (overall or for `device_id`).
  - `422 Unprocessable Content`: Missing `ph`/`rainfall`, invalid request inputs, or latest SQLite reading missing any of `N`/`P`/`K`/`temperature`/`humidity`.
  - `503 Service Unavailable`: Saved ML model is not loaded.

**Illustrative Example (Observed Against Synthetic Stored Record `id=1`):**
```json
// POST /api/predict/from-latest-sensor (Request)
{
  "device_id": "SIMULATED-esp32-node-01",
  "ph": 6.24,
  "rainfall": 240.08,
  "top_k": 3,
  "ph_source": "manual_soil_test",
  "include_geospatial_context": true
}
```
```json
// 200 OK (Response)
{
  "recommended_crop": "rice",
  "confidence": 0.985,
  "top_recommendations": [
    { "rank": 1, "crop": "rice", "probability": 0.985 },
    { "rank": 2, "crop": "jute", "probability": 0.015 },
    { "rank": 3, "crop": "pomegranate", "probability": 0.0 }
  ],
  "validated_inputs": {
    "N": 60.0,
    "P": 49.0,
    "K": 44.0,
    "temperature": 20.78,
    "humidity": 84.5,
    "ph": 6.24,
    "rainfall": 240.08
  },
  "model_info": {
    "model_name": "Random Forest",
    "feature_columns": ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"],
    "ph_required": true
  },
  "advisory": {
    "status": "pending_domain_thresholds",
    "crop": "rice",
    "observed_context": {
      "soil_moisture": 42.5,
      "tds": 310.0,
      "rainfall_mm": 240.08,
      "sar_water_sq_km": 58.55,
      "s2_mndwi_water_sq_km": 99.08,
      "era5_runoff_proxy_mm": 5.492,
      "context_date": "2026-09-30",
      "ph_source": "manual_soil_test"
    },
    "missing_context_inputs": [],
    "rule_evaluations": [],
    "notes": [
      "era5_runoff_proxy_mm represents an ERA5-Land reanalysis model proxy, not measured river discharge.",
      "No calibrated agronomic thresholds were configured; returning observed context only without inventing thresholds."
    ]
  },
  "source_sensor_reading": {
    "id": 1,
    "device_id": "SIMULATED-esp32-node-01",
    "recorded_at": null,
    "received_at": "2026-12-12T10:06:24.278466+00:00",
    "soil_moisture": 42.5,
    "tds": 310.0
  }
}
```

---

### 6.6 `GET /api/geospatial/summary`
- **Purpose:** Expose existing read-only monthly satellite water, CHIRPS rainfall, and ERA5-Land runoff proxy summary from `07_monthly_geospatial_summary.csv`.
- **Query Parameters:** `limit` (optional `int`, `1–500` — returns the trailing `limit` rows via `.tail(limit)`).
- **Success Response (`200 OK`, `GeospatialSummaryResponse`):** `study_area` (`"Haldia, Purba Medinipur, West Bengal"`), `source_file`, `runoff_proxy_disclaimer`, `total_records`, and `records` (`date`, `sar_water_sq_km`, `s2_mndwi_water_sq_km`, `rainfall_mm`, `era5_runoff_proxy_mm`, with `NaN` serialized as JSON `null`).
- **Error Responses:** `404 Not Found` if `07_monthly_geospatial_summary.csv` is missing; `422` if `limit` is outside `1–500`.

---

### 6.7 `GET /api/geospatial/water-map`
- **Purpose:** Serve the existing read-only Haldia surface water GeoJSON (`07_haldia_water_map.geojson`).
- **Request Parameters / Body:** None.
- **Success Response (`200 OK`, `application/geo+json`):** GeoJSON `FeatureCollection`.
- **Error Responses:** `404 Not Found` if `07_haldia_water_map.geojson` is missing.

---

## 7. Explicit `ph` & `rainfall`, Advisory Integration & Limitations

- **Why `ph` and `rainfall` are explicit:** The trained Random Forest model (`ML/predictor.py`) requires all 7 features (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`). Because the ESP32 node does not assume a pH sensor or rain gauge, both `ph` and `rainfall` remain mandatory on `POST /api/predict` and `POST /api/predict/from-latest-sensor` and are never imputed or fabricated.
- **Role of `soil_moisture` and `tds`:** Stored in SQLite and passed only into `ML/advisory.py` (`AdvisoryContext`)—never passed to the ML model.
- **Advisory Limitations (`ML/advisory.py`):** When `AdvisoryThresholds` are not configured (as in the backend endpoints today), `generate_advisory()` returns `"status": "pending_domain_thresholds"` with observed context and notes rather than inventing agronomic thresholds.
- **Geospatial Runoff Disclaimer:** `era5_runoff_proxy_mm` loaded via `load_latest_geospatial_context()` or `GET /api/geospatial/summary` is an ERA5-Land reanalysis model proxy, not measured river discharge.

---

## 8. Python IoT Simulator Communication (`IoT/sensor_simulator.py`)

While physical ESP32 hardware is unavailable, `IoT/sensor_simulator.py` exercises the backend ingestion path:
1. Generates synthetic readings (`temperature`, `humidity`, `N`, `P`, `K`, `soil_moisture`, `tds`, `recorded_at`) with `device_id` prefixed by `SIMULATED-`.
2. Intentionally omits `ph` and `rainfall` and never calls `/api/predict`.
3. Posts JSON via `httpx.Client(trust_env=False)` to `POST <base_url>/api/sensors/ingest`, handling network timeouts, connection errors, and HTTP `4xx`/`5xx` rejections gracefully.
4. Once ingested, readings can be inspected via `GET /api/sensors/latest` or combined with explicit `ph` and `rainfall` via `POST /api/predict/from-latest-sensor`.
