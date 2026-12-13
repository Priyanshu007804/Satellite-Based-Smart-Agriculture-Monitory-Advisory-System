# ESP32 Sensor Node Firmware Template (`IoT/`)

Configurable Arduino C++ firmware template for the **Satellite-Integrated IoT Smart Farming Advisory** project.

> **Current Status:** Template only — no physical ESP32 board or sensors have been wired or tested on hardware yet. Unconfigured sensors are disabled by default and omitted from outgoing JSON payloads so no fabricated readings are transmitted.

---

## Files

- `esp32_sensor_node.ino`: Main ESP32 sketch (Wi-Fi management, DHT22 reader, placeholder hooks for soil moisture / NPK / TDS, JSON serialization, and HTTP `POST` to the FastAPI backend).
- `config.h`: Centralized placeholders for device ID, Wi-Fi credentials, backend host/port, upload interval, and sensor pins/flags.

---

## 1. Required Arduino Libraries & Board Package

1. **ESP32 Board Support Package** (Espressif `esp32` via Arduino Boards Manager or PlatformIO `espressif32`).
   - Provides `<WiFi.h>` and `<HTTPClient.h>`.
2. **ArduinoJson** (`>= 7.0.0`, by Benoit Blanchon) — uses `JsonDocument` and `serializeJson()`.
3. **DHT sensor library** (by Adafruit) + **Adafruit Unified Sensor** (dependency of `DHT.h`).

---

## 2. How to Configure Wi-Fi

Edit `config.h` before flashing (never commit real Wi-Fi credentials):

```cpp
#define WIFI_SSID "YOUR_WIFI_SSID"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
#define WIFI_CONNECT_TIMEOUT_MS 15000UL
```

---

## 3. How to Configure Backend IP & Port

Ensure the FastAPI server from `Crop-Recommendation-ML/Backend/` is running on your host PC and reachable on the same LAN as the ESP32:

```powershell
.\.venv\Scripts\python.exe -m uvicorn Backend.app:app --host 0.0.0.0 --port 8000
```

Then update `config.h` with your host machine's LAN IPv4 address (do not use `127.0.0.1` on the ESP32):

```cpp
#define BACKEND_HOST "192.168.1.50"
#define BACKEND_PORT 8000
#define BACKEND_INGEST_PATH "/api/sensors/ingest"
#define UPLOAD_INTERVAL_MS 30000UL
```

---

## 4. How to Configure Sensor GPIO Pins & Drivers Later

All sensor pins in `config.h` default to `SENSOR_PIN_UNCONFIGURED` (`-1`) so no unverified GPIO assignments are assumed:

- **DHT22 (`DHT_DATA_PIN`):** Set to your wired digital GPIO pin (e.g., `#define DHT_DATA_PIN 4`). `setup()` and `readDHT22()` enable automatically when `DHT_DATA_PIN >= 0`.
- **Soil Moisture (`SOIL_MOISTURE_PIN`):** Assign an ESP32 **ADC1** pin (ADC2 pins conflict with Wi-Fi) and implement dry/wet calibration inside `readSoilMoisture()` in `esp32_sensor_node.ino`.
- **NPK Sensor (`NPK_SENSOR_ENABLED`):** Once the sensor model, communication protocol, pins, and register/unit scaling are confirmed from its datasheet, set `#define NPK_SENSOR_ENABLED 1` and implement `readNPK()`.
- **TDS Sensor (`TDS_SENSOR_PIN`):** Assign an ESP32 **ADC1** pin and implement ADC voltage scaling, temperature compensation (if applicable), and unit conversion inside `readTDS()`.
- **pH & Rainfall Sensors:** No physical pH sensor or rain gauge is assumed on this ESP32 node, so both are intentionally absent from the firmware payload. For crop prediction:
  - `POST /api/predict` requires all seven ML features (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`).
  - `POST /api/predict/from-latest-sensor` obtains the five available sensor features (`N`, `P`, `K`, `temperature`, `humidity`) from the latest stored reading in SQLite and still requires explicitly supplied `ph` and `rainfall`.
  - Neither prediction endpoint silently substitutes fabricated or default `ph` or `rainfall` values.

---

## 5. Implementation Status Matrix

| Component | Status | Notes |
| :--- | :--- | :--- |
| `connectToWiFi()` | Implemented | Connects/reconnects with timeout; warns if `WIFI_SSID` is still a placeholder |
| `readDHT22()` | Implemented (pin-gated) | Reads `temperature` (°C) and `humidity` (%) once `DHT_DATA_PIN >= 0` is set |
| `readSoilMoisture()` | Placeholder (`TODO`) | Returns `false` until GPIO ADC1 pin and probe calibration are added |
| `readNPK()` | Placeholder (`TODO`) | Returns `false` until protocol, pins, and scaling are implemented |
| `readTDS()` | Placeholder (`TODO`) | Returns `false` until GPIO ADC1 pin and probe calibration are added |
| `buildSensorJsonPayload()` | Implemented | Serializes `device_id` plus only valid, active sensor keys (`temperature`, `humidity`, `N`, `P`, `K`, `soil_moisture`, `tds`) |
| `postSensorPayload()` | Implemented | Sends HTTP `POST /api/sensors/ingest` (`application/json`) and logs HTTP status/errors |

### JSON Payload Contract (`POST /api/sensors/ingest`)
Illustrative payload when all confirmed sensors are enabled (matches `Backend/schemas.py` `SensorIngestRequest`):

```json
{
  "device_id": "esp32-node-01",
  "temperature": 28.5,
  "humidity": 65.0,
  "N": 90,
  "P": 42,
  "K": 43,
  "soil_moisture": 45.0,
  "tds": 310
}
```

---

## 6. How to Upload Firmware Once Hardware Is Available

1. Open `Crop-Recommendation-ML/IoT/esp32_sensor_node.ino` in **Arduino IDE** (or import into **PlatformIO**).
2. Install the **ESP32** board package and the libraries listed in Section 1.
3. Update `config.h` with your Wi-Fi credentials, backend LAN IP, confirmed sensor pins, and calibrated `readSoilMoisture` / `readNPK` / `readTDS` implementations.
4. Select your exact ESP32 board and COM port in Arduino IDE.
5. Click **Upload** and open **Serial Monitor** at `115200` baud to verify Wi-Fi connection, sensor readings, JSON payload output, and `201` HTTP responses from `/api/sensors/ingest`.
