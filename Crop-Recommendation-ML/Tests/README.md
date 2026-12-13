# Testing & Verification Documentation (`Crop-Recommendation-ML/Tests`)

Documentation of the automated test suite (`Tests/test_backend_api.py`) and end-to-end verification results for the **Crop Recommendation ML Pipeline**, **Sensor-Based FastAPI Backend**, and **IoT-to-Backend Software Integration**.

---

## 1. Testing Overview & Scope

Testing covers:
- All 7 FastAPI REST endpoints in `Backend/app.py` via `fastapi.testclient.TestClient`.
- SQLite sensor reading persistence and retrieval (`Backend/storage.py`) using isolated `pytest` `tmp_path` databases.
- Real ML artifact loading and inference (`models/best_crop_model.joblib`, `models/preprocessor.joblib`, `ML/predictor.py`, `ML/advisory.py`).
- Sensor-to-prediction workflow (`POST /api/predict/from-latest-sensor`) including `IoT/sensor_simulator.py` integration.
- Read-only geospatial API responses (`07_monthly_geospatial_summary.csv` and `07_haldia_water_map.geojson`) and missing-file `404` handling.
- Live Uvicorn + `IoT/sensor_simulator.py` integration verification and static inspection of `IoT/esp32_sensor_node.ino` / `IoT/config.h`.

---

## 2. Test Environment & Dependencies

- **Python Virtual Environment:** `Crop-Recommendation-ML/.venv` (`Python 3.14.2`, `pytest 9.2.0`, `fastapi 0.168.0`, `httpx 0.29.0`, `pydantic 2.14.4`, `scikit-learn 1.10.0`, `pandas 3.1.2`).
- **Required Packages:** Listed in `Backend/requirements.txt` (`fastapi`, `uvicorn[standard]`, `pydantic`, `pandas`, `scikit-learn`, `joblib`, `httpx`, `pytest`).
- **Database Isolation:** The `client` fixture in `Tests/test_backend_api.py` creates a fresh temporary SQLite file (`tmp_path / "test_sensor_readings.db"`) via `Settings(...)` so tests never mutate runtime data.

---

## 3. How to Execute Automated Tests

From `Crop-Recommendation-ML/`:

```powershell
.\.venv\Scripts\python.exe -m pytest -v Tests\test_backend_api.py
```

---

## 4. All 12 Automated Test Cases (`Tests/test_backend_api.py`)

| # | Test Function | Purpose & Verified Assertions |
| :---: | :--- | :--- |
| 1 | `test_health_endpoint` | Verifies `GET /api/health` returns `200` with `status == "healthy"`, `model_loaded=True`, `model_name == "Random Forest"`, `preprocessor_loaded=True`, `database_ready=True`, `geospatial_summary_available=True`, `water_map_available=True`, and `ph_required_for_prediction=True`. |
| 2 | `test_cors_headers` | Verifies `GET /api/health` with `Origin: http://localhost:5173` returns `access-control-allow-origin: http://localhost:5173`. |
| 3 | `test_sensor_ingest_and_latest_sqlite_roundtrip` | Verifies `404` on empty DB (`GET /api/sensors/latest`), `201` ingestion without `ph` (`ph: null`, `rainfall: null`, `received_at`, `hardware_notes`), `nitrogen`/`phosphorus`/`potassium` alias ingestion, latest reading retrieval, `?device_id=...` filtering, and `404` for unknown `device_id`. |
| 4 | `test_sensor_ingest_invalid_payloads` | Verifies `422` rejection on `POST /api/sensors/ingest` for empty measurements, blank `device_id`, `humidity=125.0`, boolean `temperature=True`, out-of-range `ph=15.5`, extra unknown keys, and malformed JSON. |
| 5 | `test_predict_endpoint_valid_samples_and_advisory` | Verifies `POST /api/predict` on untouched `rice` and `chickpea` samples (`200`), Top-3 descending probabilities, `model_info["ph_required"] is True`, and optional `advisory_context` returning `status="pending_domain_thresholds"` with `soil_moisture` and read-only `sar_water_sq_km`. |
| 6 | `test_predict_endpoint_invalid_and_missing_ph` | Verifies `422` on `POST /api/predict` when `ph` is missing, out of range (`ph=16.0`), negative `N=-5`, boolean `N=True`, or non-numeric `N="invalid"`. |
| 7 | `test_geospatial_summary_and_water_map` | Verifies `GET /api/geospatial/summary` returns `38` records (`null` for `NaN` months, `"PROXY"` disclaimer, `?limit=5` support) and `GET /api/geospatial/water-map` returns `application/geo+json` `FeatureCollection` with `219` features. |
| 8 | `test_missing_geospatial_files_return_404` | Verifies `404` on `/api/geospatial/summary` and `/api/geospatial/water-map` when geospatial files are absent. |
| 9 | `test_predict_from_latest_sensor_404_when_no_reading` | Verifies `POST /api/predict/from-latest-sensor` returns `404` on an empty DB and when filtering for an unknown `device_id`. |
| 10 | `test_predict_from_latest_sensor_422_missing_stored_fields` | Verifies `POST /api/predict/from-latest-sensor` returns `422` listing exact missing sensor fields (`P`, `K`, `humidity`) when the latest stored reading is incomplete. |
| 11 | `test_predict_from_latest_sensor_422_invalid_request_inputs` | Verifies `422` on `POST /api/predict/from-latest-sensor` for missing `ph`, missing `rainfall`, out-of-range values (`ph=15.0`, `ph=-0.5`, `rainfall=1200.0`, `rainfall=-5.0`), booleans (`ph=True`, `rainfall=False`, `top_k=True`), non-numeric `ph`, blank `device_id`, and raw JSON `NaN`/`Infinity`. |
| 12 | `test_predict_from_latest_sensor_simulator_and_device_filtering` | Verifies ingesting via `generate_simulated_reading()`, multi-device `device_id` filtering, `top_k=5` and default `top_k=3`, exclusion of `soil_moisture`/`tds` from `validated_inputs`, `source_sensor_reading` traceability, and `include_geospatial_context` toggling. |

---

## 5. Coverage Summary by Functional Area

- **API Endpoints (`7 / 7` covered):** `/api/health`, `/api/sensors/ingest`, `/api/sensors/latest`, `/api/predict`, `/api/predict/from-latest-sensor`, `/api/geospatial/summary`, `/api/geospatial/water-map`.
- **SQLite Ingestion & Retrieval:** Covered by tests 3, 9, 10, 11, and 12 (verifying `NULL` preservation when `ph` or `rainfall` is omitted, alias mapping, and `device_id` filtering).
- **Sensor-to-Prediction Integration:** Covered by tests 9–12 (validating both failure modes when stored fields are `NULL` and end-to-end prediction from simulated ESP32 records).
- **Invalid Input & Error Handling:** Covered by tests 4, 6, 8, 9, 10, and 11 (`404`, `422`, booleans, `NaN`/`Infinity`, extra fields, malformed JSON).

---

## 6. Python Simulator Live Backend Verification

Verified live against `uvicorn Backend.app:app --host 127.0.0.1 --port 8013` using an isolated temporary SQLite database (`AGRO_DATABASE_PATH`):
- Ran `IoT/sensor_simulator.py --base-url http://127.0.0.1:8013 --count 2 --interval 0.2 --seed 7`.
- **Synthetic Data Tagging:** Both payloads used `device_id: "SIMULATED-esp32-node-01"` (explicitly labeled as synthetic) and omitted `ph` and `rainfall`.
- **Result:** **`2 / 2` successful `HTTP 201` uploads** (`SIMULATOR_EXIT=0`).
- Follow-up live checks against the same server confirmed:
  - `GET /api/sensors/latest` returned `id=2`, `device_id="SIMULATED-esp32-node-01"`, `ph=null`, `rainfall=null`.
  - `POST /api/predict/from-latest-sensor` returned `200` with `source_sensor_reading.id == 2` and `advisory.status == "pending_domain_thresholds"`.
- Additional simulator error-handling verification (on port `8012` / unreachable port `59999`) confirmed graceful `422` rejection reporting and clean timeout exit (`code 1`) without crashes.

---

## 7. ESP32 Firmware Static Inspection Results

`IoT/esp32_sensor_node.ino` and `IoT/config.h` were verified via **static inspection only**:
- Generated JSON keys (`['K', 'N', 'P', 'device_id', 'humidity', 'soil_moisture', 'tds', 'temperature']`) match `SensorIngestRequest` in `Backend/schemas.py`.
- Configured endpoint path matches `/api/sensors/ingest`.
- All unconfirmed GPIO pins remain `SENSOR_PIN_UNCONFIGURED` (`-1`), `NPK_SENSOR_ENABLED` is `0`, `ph` is omitted, and no hardcoded fake readings exist.

---

## 8. Final Verification Summary

- **Automated Backend Tests (`pytest -v Tests\test_backend_api.py`):** **`12 / 12` passed** (`3.94s`; 1 benign `StarletteDeprecationWarning` regarding `httpx` in `fastapi.testclient`).
- **Python Simulator Live Verification:** **`2 / 2` HTTP `201` uploads** against live Uvicorn + SQLite, plus `GET /api/sensors/latest` and `POST /api/predict/from-latest-sensor` roundtrip verified.
- **ESP32 Firmware Template:** Passed static inspection for syntax structure, JSON keys, and endpoint alignment.

---

## 9. Remaining Testing Limitations

1. **No Physical ESP32 Compilation or Hardware Testing:** Neither `arduino-cli` compilation against the ESP32 Arduino core nor flashing/execution on a physical ESP32 board with sensors (`DHT22`, soil moisture, NPK, TDS) was performed.
2. **No Real Hardware Sensor Data:** All sensor ingestion tests used either `TestClient` payloads or synthetic readings labeled `SIMULATED-` from `IoT/sensor_simulator.py`.
3. **Standalone ML Scripts Separate from `pytest`:** `ML/preprocessing.py`, `ML/evaluate.py`, and `ML/predictor.py` were verified via direct CLI execution rather than separate `pytest` unit test files.
