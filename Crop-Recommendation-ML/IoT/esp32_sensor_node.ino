/*
 * Satellite-Integrated IoT Smart Farming Advisory
 * Configurable ESP32 Sensor Node Firmware Template (Phase 7B.1)
 *
 * Confirmed node hardware scope (pending final wiring & calibration):
 *   - ESP32 + DHT22 + Soil Moisture + NPK + TDS
 *   - No pH sensor is assumed.
 *
 * Unconfigured sensors remain disabled and are omitted from JSON payloads
 * so fabricated values are never sent to the FastAPI backend.
 */

#include "config.h"

#include <ArduinoJson.h>
#include <DHT.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <math.h>

#if (DHT_DATA_PIN >= 0)
static DHT dhtSensor(DHT_DATA_PIN, DHT22);
#endif

static unsigned long lastUploadAttemptMs = 0;
static bool initialAttemptDone = false;

// ============================================================================
// 1. Wi-Fi Connection Management
// ============================================================================
bool connectToWiFi() {
  if (WiFi.status() == WL_CONNECTED) {
    return true;
  }

  if (String(WIFI_SSID) == "YOUR_WIFI_SSID") {
    Serial.println("[WARN] Wi-Fi SSID is still a placeholder in config.h.");
    return false;
  }

  Serial.print("[INFO] Connecting to Wi-Fi SSID: ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  const unsigned long startMs = millis();
  while (WiFi.status() != WL_CONNECTED &&
         (millis() - startMs) < WIFI_CONNECT_TIMEOUT_MS) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("[INFO] Wi-Fi connected. IP: ");
    Serial.println(WiFi.localIP());
    return true;
  }

  Serial.println("[ERROR] Wi-Fi connection timed out.");
  return false;
}

// ============================================================================
// 2. DHT22 Temperature & Humidity Reading
// ============================================================================
bool readDHT22(float& temperatureC, float& humidityPct) {
#if (DHT_DATA_PIN >= 0)
  const float temp = dhtSensor.readTemperature();
  const float hum = dhtSensor.readHumidity();

  if (isnan(temp) || isnan(hum)) {
    Serial.println("[WARN] DHT22 returned NaN; skipping temperature/humidity.");
    return false;
  }

  temperatureC = temp;
  humidityPct = hum;
  return true;
#else
  (void)temperatureC;
  (void)humidityPct;
  // TODO: Set DHT_DATA_PIN in config.h to enable DHT22 readings.
  return false;
#endif
}

// ============================================================================
// 3. Soil Moisture Reading Placeholder
// ============================================================================
bool readSoilMoisture(float& soilMoistureOut) {
#if (SOIL_MOISTURE_PIN >= 0)
  // TODO: Implement ADC reading and calibrated dry/wet conversion for the
  // confirmed soil moisture probe model and measurement units.
  (void)soilMoistureOut;
  return false;
#else
  (void)soilMoistureOut;
  // TODO: Set SOIL_MOISTURE_PIN in config.h and implement calibrated reading.
  return false;
#endif
}

// ============================================================================
// 4. NPK Reading Placeholder
// ============================================================================
bool readNPK(float& nOut, float& pOut, float& kOut) {
#if (NPK_SENSOR_ENABLED == 1)
  // TODO: Implement NPK sensor communication (protocol, pins, register map,
  // and unit scaling) once the hardware model and datasheet are confirmed.
  (void)nOut;
  (void)pOut;
  (void)kOut;
  return false;
#else
  (void)nOut;
  (void)pOut;
  (void)kOut;
  // TODO: Enable NPK_SENSOR_ENABLED in config.h and implement sensor driver.
  return false;
#endif
}

// ============================================================================
// 5. TDS Reading Placeholder
// ============================================================================
bool readTDS(float& tdsOut) {
#if (TDS_SENSOR_PIN >= 0)
  // TODO: Implement ADC sampling, voltage reference scaling, optional
  // temperature compensation, and calibrated TDS conversion for the probe.
  (void)tdsOut;
  return false;
#else
  (void)tdsOut;
  // TODO: Set TDS_SENSOR_PIN in config.h and implement calibrated reading.
  return false;
#endif
}

// ============================================================================
// Collect Only Configured & Valid Sensor Measurements
// ============================================================================
bool collectSensorReadings(SensorReading& reading) {
  reading.hasTemperature = false;
  reading.hasHumidity = false;
  reading.hasSoilMoisture = false;
  reading.hasNPK = false;
  reading.hasTDS = false;

  float tempC = 0.0f;
  float humPct = 0.0f;
  if (readDHT22(tempC, humPct)) {
    reading.hasTemperature = true;
    reading.temperature = tempC;
    reading.hasHumidity = true;
    reading.humidity = humPct;
  }

  float moisture = 0.0f;
  if (readSoilMoisture(moisture)) {
    reading.hasSoilMoisture = true;
    reading.soilMoisture = moisture;
  }

  float nVal = 0.0f;
  float pVal = 0.0f;
  float kVal = 0.0f;
  if (readNPK(nVal, pVal, kVal)) {
    reading.hasNPK = true;
    reading.nitrogen = nVal;
    reading.phosphorus = pVal;
    reading.potassium = kVal;
  }

  float tdsVal = 0.0f;
  if (readTDS(tdsVal)) {
    reading.hasTDS = true;
    reading.tds = tdsVal;
  }

  return reading.hasTemperature || reading.hasHumidity ||
         reading.hasSoilMoisture || reading.hasNPK || reading.hasTDS;
}

// ============================================================================
// 6. JSON Payload Generation (Matches Backend SensorIngestRequest Schema)
// ============================================================================
String buildSensorJsonPayload(const SensorReading& reading) {
  JsonDocument doc;
  doc["device_id"] = DEVICE_ID;

  if (reading.hasTemperature) {
    doc["temperature"] = reading.temperature;
  }
  if (reading.hasHumidity) {
    doc["humidity"] = reading.humidity;
  }
  if (reading.hasNPK) {
    doc["N"] = reading.nitrogen;
    doc["P"] = reading.phosphorus;
    doc["K"] = reading.potassium;
  }
  if (reading.hasSoilMoisture) {
    doc["soil_moisture"] = reading.soilMoisture;
  }
  if (reading.hasTDS) {
    doc["tds"] = reading.tds;
  }

  String payload;
  serializeJson(doc, payload);
  return payload;
}

// ============================================================================
// 7 & 8. HTTP POST to /api/sensors/ingest with Response & Error Handling
// ============================================================================
bool postSensorPayload(const String& jsonPayload) {
  if (String(BACKEND_HOST) == "YOUR_BACKEND_HOST_IP") {
    Serial.println("[WARN] BACKEND_HOST is still a placeholder in config.h.");
    return false;
  }

  if (!connectToWiFi()) {
    return false;
  }

  const String url = String("http://") + BACKEND_HOST + ":" +
                     String(BACKEND_PORT) + BACKEND_INGEST_PATH;

  HTTPClient http;
  http.setTimeout(HTTP_TIMEOUT_MS);

  if (!http.begin(url)) {
    Serial.println("[ERROR] HTTPClient failed to initialize URL: " + url);
    return false;
  }

  http.addHeader("Content-Type", "application/json");
  const int httpStatusCode = http.POST(jsonPayload);

  if (httpStatusCode > 0) {
    const String responseBody = http.getString();
    Serial.print("[INFO] HTTP POST status: ");
    Serial.println(httpStatusCode);

    if (httpStatusCode >= 200 && httpStatusCode < 300) {
      Serial.println("[INFO] Backend accepted reading: " + responseBody);
      http.end();
      return true;
    }

    Serial.println("[ERROR] Backend rejected payload: " + responseBody);
    http.end();
    return false;
  }

  Serial.print("[ERROR] HTTP POST failed: ");
  Serial.println(http.errorToString(httpStatusCode));
  http.end();
  return false;
}

// ============================================================================
// Arduino Setup & Main Loop
// ============================================================================
void setup() {
  Serial.begin(SERIAL_BAUD_RATE);
  delay(200);
  Serial.println();
  Serial.println("=== Smart Farming ESP32 Sensor Node (Template) ===");

#if (DHT_DATA_PIN >= 0)
  dhtSensor.begin();
  Serial.print("[INFO] DHT22 initialized on GPIO ");
  Serial.println(DHT_DATA_PIN);
#else
  Serial.println("[INFO] DHT22 unconfigured (DHT_DATA_PIN < 0).");
#endif

  connectToWiFi();
}

void loop() {
  const unsigned long nowMs = millis();
  if (initialAttemptDone && (nowMs - lastUploadAttemptMs) < UPLOAD_INTERVAL_MS) {
    return;
  }

  initialAttemptDone = true;
  lastUploadAttemptMs = nowMs;

  SensorReading reading;
  if (!collectSensorReadings(reading)) {
    Serial.println(
        "[INFO] No configured sensor readings available; skipping HTTP POST "
        "(no fabricated data sent)."
    );
    return;
  }

  const String jsonPayload = buildSensorJsonPayload(reading);
  Serial.println("[INFO] Generated JSON payload: " + jsonPayload);
  postSensorPayload(jsonPayload);
}
