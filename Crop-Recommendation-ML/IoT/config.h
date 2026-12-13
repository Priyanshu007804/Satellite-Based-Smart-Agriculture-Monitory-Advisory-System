#ifndef CONFIG_H
#define CONFIG_H

#include <Arduino.h>

// ============================================================================
// Device Identity
// ============================================================================
#define DEVICE_ID "esp32-node-01"

// ============================================================================
// Wi-Fi Configuration (PLACEHOLDERS — replace before flashing)
// ============================================================================
#define WIFI_SSID "YOUR_WIFI_SSID"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
#define WIFI_CONNECT_TIMEOUT_MS 15000UL

// ============================================================================
// FastAPI Backend Configuration (PLACEHOLDERS — set your LAN IP / host)
// ============================================================================
#define BACKEND_HOST "YOUR_BACKEND_HOST_IP"
#define BACKEND_PORT 8000
#define BACKEND_INGEST_PATH "/api/sensors/ingest"
#define HTTP_TIMEOUT_MS 10000

// ============================================================================
// Upload Schedule & Serial Configuration
// ============================================================================
#define SERIAL_BAUD_RATE 115200UL
#define UPLOAD_INTERVAL_MS 30000UL  // 30 seconds (configurable)

// ============================================================================
// Sensor Hardware Configuration (PLACEHOLDERS — do not assume GPIO pins)
// Keep unconfigured pins set to SENSOR_PIN_UNCONFIGURED (-1).
// ============================================================================
#define SENSOR_PIN_UNCONFIGURED -1

// TODO: Set DHT22 digital GPIO pin after confirming ESP32 wiring.
#define DHT_DATA_PIN SENSOR_PIN_UNCONFIGURED

// TODO: Set soil moisture analog ADC1 pin and dry/wet calibration values
// once sensor model and ESP32 ADC wiring are confirmed.
// Note: Avoid ESP32 ADC2 pins while Wi-Fi is active.
#define SOIL_MOISTURE_PIN SENSOR_PIN_UNCONFIGURED

// TODO: Configure NPK sensor interface, pins, and scaling once hardware
// datasheet and communication protocol are confirmed.
#define NPK_SENSOR_ENABLED 0

// TODO: Set TDS analog ADC1 pin and conversion/calibration constants once
// probe specifications and voltage range are confirmed.
#define TDS_SENSOR_PIN SENSOR_PIN_UNCONFIGURED

// Note: No pH sensor is assumed on this ESP32 node.

// ============================================================================
// Shared Sensor Reading Container
// Defined in config.h so Arduino IDE auto-prototypes compile cleanly.
// ============================================================================
struct SensorReading {
  bool hasTemperature = false;
  float temperature = 0.0f;

  bool hasHumidity = false;
  float humidity = 0.0f;

  bool hasSoilMoisture = false;
  float soilMoisture = 0.0f;

  bool hasNPK = false;
  float nitrogen = 0.0f;
  float phosphorus = 0.0f;
  float potassium = 0.0f;

  bool hasTDS = false;
  float tds = 0.0f;
};

#endif  // CONFIG_H
