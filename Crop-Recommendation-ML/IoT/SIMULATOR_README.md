# Python IoT Sensor Simulator (`sensor_simulator.py`)

A Python test client inside `Crop-Recommendation-ML/IoT/` that sends **clearly labeled synthetic/simulated** sensor payloads to `POST /api/sensors/ingest` for testing the FastAPI backend and SQLite storage while no physical ESP32 hardware is attached.

> **Important Notice on Synthetic Data:**  
> All values produced by `sensor_simulator.py` are **SIMULATED** (randomly sampled within valid domain bounds for pipeline testing). They are **not** real hardware measurements, every simulated `device_id` is prefixed with `SIMULATED-`, `ph` and `rainfall` are intentionally omitted, and the simulator never triggers `/api/predict`.

---

## 1. Start the FastAPI Server

From `Crop-Recommendation-ML/`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --host 127.0.0.1 --port 8000
```

*(Optional)* To test into a separate SQLite file instead of the default `Backend/data/sensor_readings.db`:

```powershell
$env:AGRO_DATABASE_PATH = "$env:TEMP\simulated_sensors.db"
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --host 127.0.0.1 --port 8000
```

---

## 2. Run the Simulator

From `Crop-Recommendation-ML/`:

### Send a Single Simulated Reading
```powershell
.\.venv\Scripts\python.exe IoT\sensor_simulator.py --count 1
```

### Send Multiple Simulated Readings at a Custom Interval
```powershell
.\.venv\Scripts\python.exe IoT\sensor_simulator.py --count 5 --interval 2.0 --seed 42
```

### Run Continuously Until Stopped (`Ctrl+C`)
```powershell
.\.venv\Scripts\python.exe IoT\sensor_simulator.py --count 0 --interval 10.0
```

---

## 3. Change the Backend URL or Device ID

Use `--base-url` to target another host/port, and `--device-id` to set a custom simulated identifier (automatically prefixed with `SIMULATED-` if omitted):

```powershell
.\.venv\Scripts\python.exe IoT\sensor_simulator.py --base-url http://127.0.0.1:8012 --device-id node-alpha --count 3 --interval 1.0
```

---

## 4. Payload Schema Sent (`POST /api/sensors/ingest`)

Matches `Backend/schemas.py` (`SensorIngestRequest`):

- `device_id`: Always tagged with `SIMULATED-` (e.g., `"SIMULATED-esp32-node-01"`)
- `recorded_at`: UTC ISO-8601 timestamp
- `temperature`: `float` (`18.0` – `36.0` °C, synthetic)
- `humidity`: `float` (`40.0` – `92.0` %, synthetic)
- `N`: `float` (`10.0` – `130.0`, synthetic)
- `P`: `float` (`10.0` – `120.0`, synthetic)
- `K`: `float` (`10.0` – `180.0`, synthetic)
- `soil_moisture`: `float` (`20.0` – `80.0`, synthetic)
- `tds`: `float` (`120.0` – `650.0`, synthetic)
- **`ph` and `rainfall`:** Intentionally **not** sent.

---

## 5. Error Handling & Exit Codes

- Connection failures, timeouts, and HTTP `4xx`/`5xx` backend rejections are caught and printed clearly without crashing.
- Returns exit code `0` when all scheduled uploads succeed (`HTTP 2xx`), and `1` if any upload fails.
