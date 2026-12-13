"""End-to-end tests for the Crop Recommendation FastAPI Backend."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

CROP_ML_ROOT = Path(__file__).resolve().parent.parent
if str(CROP_ML_ROOT) not in sys.path:
    sys.path.insert(0, str(CROP_ML_ROOT))

from Backend.app import create_app
from Backend.config import REPO_ROOT, Settings


@pytest.fixture()
def client(tmp_path: Path):
    """Create a TestClient backed by an isolated temporary SQLite DB and real ML artifacts."""
    test_settings = Settings(
        database_path=tmp_path / "test_sensor_readings.db",
        geospatial_outputs_dir=REPO_ROOT / "GeoSpatial Data modelling" / "outputs",
    )
    app = create_app(test_settings)
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_name"] == "Random Forest"
    assert body["preprocessor_loaded"] is True
    assert body["database_ready"] is True
    assert body["geospatial_summary_available"] is True
    assert body["water_map_available"] is True
    assert body["ph_required_for_prediction"] is True


def test_cors_headers(client: TestClient) -> None:
    resp = client.get(
        "/api/health",
        headers={"Origin": "http://localhost:5173"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_sensor_ingest_and_latest_sqlite_roundtrip(client: TestClient) -> None:
    # Empty database should return 404 on /api/sensors/latest
    empty_resp = client.get("/api/sensors/latest")
    assert empty_resp.status_code == 404

    # Realistic ESP32 + DHT22 + soil moisture + NPK + TDS payload WITHOUT pH sensor
    esp32_payload = {
        "device_id": "esp32-haldia-01",
        "N": 82.0,
        "P": 45.0,
        "K": 40.0,
        "temperature": 26.4,
        "humidity": 78.5,
        "soil_moisture": 44.2,
        "tds": 325.0,
    }
    ingest_resp = client.post("/api/sensors/ingest", json=esp32_payload)
    assert ingest_resp.status_code == 201
    stored = ingest_resp.json()
    assert stored["id"] == 1
    assert stored["device_id"] == "esp32-haldia-01"
    assert stored["ph"] is None
    assert stored["rainfall"] is None
    assert stored["received_at"]
    assert len(stored["hardware_notes"]) >= 1

    # Second reading from another device using nitrogen/phosphorus/potassium aliases
    second_payload = {
        "device_id": "esp32-haldia-02",
        "recorded_at": "2026-12-12T09:30:00Z",
        "nitrogen": 25.0,
        "phosphorus": 68.0,
        "potassium": 77.0,
        "temperature": 20.1,
        "humidity": 15.2,
        "soil_moisture": 18.0,
        "tds": 210.0,
    }
    second_resp = client.post("/api/sensors/ingest", json=second_payload)
    assert second_resp.status_code == 201

    # Latest overall should be esp32-haldia-02
    latest_resp = client.get("/api/sensors/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["device_id"] == "esp32-haldia-02"
    assert latest_resp.json()["N"] == 25.0

    # Filtered by device_id should return esp32-haldia-01
    filtered_resp = client.get("/api/sensors/latest", params={"device_id": "esp32-haldia-01"})
    assert filtered_resp.status_code == 200
    assert filtered_resp.json()["device_id"] == "esp32-haldia-01"
    assert filtered_resp.json()["tds"] == 325.0

    # Unknown device should return 404
    missing_device = client.get("/api/sensors/latest", params={"device_id": "unknown-node"})
    assert missing_device.status_code == 404


def test_sensor_ingest_invalid_payloads(client: TestClient) -> None:
    invalid_payloads = [
        {"device_id": "esp32-01"},  # No sensor readings
        {"device_id": "   ", "temperature": 25.0},  # Blank device_id
        {"device_id": "esp32-01", "humidity": 125.0},  # Humidity > 100
        {"device_id": "esp32-01", "temperature": True},  # Boolean instead of float
        {"device_id": "esp32-01", "ph": 15.5},  # Out-of-range pH
        {"device_id": "esp32-01", "temperature": 25.0, "unknown_field": 1},  # Extra field
    ]
    for payload in invalid_payloads:
        resp = client.post("/api/sensors/ingest", json=payload)
        assert resp.status_code == 422

    # Malformed JSON body
    bad_json = client.post(
        "/api/sensors/ingest",
        content="{not-valid-json",
        headers={"Content-Type": "application/json"},
    )
    assert bad_json.status_code == 422


def test_predict_endpoint_valid_samples_and_advisory(client: TestClient) -> None:
    # Actual untouched test sample for rice
    rice_payload = {
        "N": 60,
        "P": 49,
        "K": 44,
        "temperature": 20.77576147,
        "humidity": 84.49774397,
        "ph": 6.244841491,
        "rainfall": 240.0810647,
        "advisory_context": {
            "soil_moisture": 42.5,
            "tds": 310.0,
            "ph_source": "manual_test_input",
            "include_geospatial_context": True,
        },
    }
    resp = client.post("/api/predict", json=rice_payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["recommended_crop"] == "rice"
    assert body["confidence"] > 0.9
    assert len(body["top_recommendations"]) == 3
    probs = [item["probability"] for item in body["top_recommendations"]]
    assert probs == sorted(probs, reverse=True)
    assert body["model_info"]["ph_required"] is True
    assert body["advisory"]["status"] == "pending_domain_thresholds"
    assert body["advisory"]["observed_context"]["soil_moisture"] == 42.5
    assert "sar_water_sq_km" in body["advisory"]["observed_context"]

    # Actual untouched test sample for chickpea
    chickpea_payload = {
        "N": 25,
        "P": 68,
        "K": 77,
        "temperature": 20.09340593,
        "humidity": 15.11279612,
        "ph": 7.701446446,
        "rainfall": 85.74904898,
    }
    resp2 = client.post("/api/predict", json=chickpea_payload)
    assert resp2.status_code == 200
    assert resp2.json()["recommended_crop"] == "chickpea"
    assert len(resp2.json()["top_recommendations"]) == 3


def test_predict_endpoint_invalid_and_missing_ph(client: TestClient) -> None:
    # Missing pH must fail validation (hardware pH sensor is not assumed)
    missing_ph = {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 21.0,
        "humidity": 82.0,
        "rainfall": 200.0,
    }
    assert client.post("/api/predict", json=missing_ph).status_code == 422

    # Out-of-range, negative, boolean, and non-numeric values must fail
    invalid_cases = [
        {"N": 90, "P": 42, "K": 43, "temperature": 21.0, "humidity": 82.0, "ph": 16.0, "rainfall": 200.0},
        {"N": -5, "P": 42, "K": 43, "temperature": 21.0, "humidity": 82.0, "ph": 6.5, "rainfall": 200.0},
        {"N": True, "P": 42, "K": 43, "temperature": 21.0, "humidity": 82.0, "ph": 6.5, "rainfall": 200.0},
        {"N": "invalid", "P": 42, "K": 43, "temperature": 21.0, "humidity": 82.0, "ph": 6.5, "rainfall": 200.0},
    ]
    for payload in invalid_cases:
        assert client.post("/api/predict", json=payload).status_code == 422


def test_geospatial_summary_and_water_map(client: TestClient) -> None:
    summary_resp = client.get("/api/geospatial/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["study_area"] == "Haldia, Purba Medinipur, West Bengal"
    assert summary["source_file"] == "07_monthly_geospatial_summary.csv"
    assert "PROXY" in summary["runoff_proxy_disclaimer"]
    assert summary["total_records"] == 38
    assert len(summary["records"]) == 38
    # Verify NaN months serialize cleanly as JSON null (None)
    assert summary["records"][0]["date"] == "2023-10"
    assert summary["records"][0]["sar_water_sq_km"] is None

    limited_resp = client.get("/api/geospatial/summary", params={"limit": 5})
    assert limited_resp.status_code == 200
    assert limited_resp.json()["total_records"] == 5

    water_resp = client.get("/api/geospatial/water-map")
    assert water_resp.status_code == 200
    assert "geo+json" in water_resp.headers.get("content-type", "")
    water_geojson = water_resp.json()
    assert water_geojson["type"] == "FeatureCollection"
    assert len(water_geojson["features"]) == 219


def test_missing_geospatial_files_return_404(tmp_path: Path) -> None:
    missing_settings = Settings(
        database_path=tmp_path / "missing_geo_test.db",
        geospatial_outputs_dir=tmp_path / "nonexistent_outputs",
    )
    app = create_app(missing_settings)
    with TestClient(app) as local_client:
        assert local_client.get("/api/geospatial/summary").status_code == 404
        assert local_client.get("/api/geospatial/water-map").status_code == 404


def test_predict_from_latest_sensor_404_when_no_reading(client: TestClient) -> None:
    resp = client.post(
        "/api/predict/from-latest-sensor",
        json={"ph": 6.5, "rainfall": 200.0},
    )
    assert resp.status_code == 404
    assert "No sensor readings" in resp.json()["detail"]

    # Unknown device filter after ingesting another device should also 404
    client.post(
        "/api/sensors/ingest",
        json={
            "device_id": "esp32-node-01",
            "N": 80,
            "P": 45,
            "K": 40,
            "temperature": 24.0,
            "humidity": 80.0,
        },
    )
    filtered_resp = client.post(
        "/api/predict/from-latest-sensor",
        json={"device_id": "missing-node", "ph": 6.5, "rainfall": 200.0},
    )
    assert filtered_resp.status_code == 404
    assert "missing-node" in filtered_resp.json()["detail"]


def test_predict_from_latest_sensor_422_missing_stored_fields(client: TestClient) -> None:
    # Store an incomplete sensor reading missing P, K, and humidity
    ingest_resp = client.post(
        "/api/sensors/ingest",
        json={
            "device_id": "esp32-partial",
            "N": 75.0,
            "temperature": 25.5,
            "soil_moisture": 42.0,
            "tds": 300.0,
        },
    )
    assert ingest_resp.status_code == 201

    resp = client.post(
        "/api/predict/from-latest-sensor",
        json={"ph": 6.5, "rainfall": 180.0},
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert "P" in detail
    assert "K" in detail
    assert "humidity" in detail
    assert "N" not in detail.split(":")[-1]


def test_predict_from_latest_sensor_422_invalid_request_inputs(client: TestClient) -> None:
    client.post(
        "/api/sensors/ingest",
        json={
            "device_id": "esp32-valid",
            "N": 60,
            "P": 49,
            "K": 44,
            "temperature": 20.8,
            "humidity": 84.5,
        },
    )

    invalid_requests = [
        {"rainfall": 200.0},  # missing pH
        {"ph": 6.5},  # missing rainfall
        {"ph": 15.0, "rainfall": 200.0},  # pH out of [0, 14]
        {"ph": -0.5, "rainfall": 200.0},  # negative pH
        {"ph": 6.5, "rainfall": 1200.0},  # rainfall out of [0, 1000]
        {"ph": 6.5, "rainfall": -5.0},  # negative rainfall
        {"ph": True, "rainfall": 200.0},  # boolean pH
        {"ph": 6.5, "rainfall": False},  # boolean rainfall
        {"ph": "abc", "rainfall": 200.0},  # non-numeric pH
        {"ph": 6.5, "rainfall": 200.0, "top_k": True},  # boolean top_k
        {"ph": 6.5, "rainfall": 200.0, "device_id": "   "},  # blank device_id
    ]
    for payload in invalid_requests:
        resp = client.post("/api/predict/from-latest-sensor", json=payload)
        assert resp.status_code == 422

    # Raw JSON with NaN/Infinity must also be rejected cleanly with 422
    for raw_body in ('{"ph": NaN, "rainfall": 200.0}', '{"ph": 6.5, "rainfall": Infinity}'):
        non_finite_resp = client.post(
            "/api/predict/from-latest-sensor",
            content=raw_body,
            headers={"Content-Type": "application/json"},
        )
        assert non_finite_resp.status_code == 422


def test_predict_from_latest_sensor_simulator_and_device_filtering(client: TestClient) -> None:
    import random
    from IoT.sensor_simulator import generate_simulated_reading

    # 1. Ingest a simulated reading from device A
    sim_payload = generate_simulated_reading(
        device_id="SIMULATED-node-a",
        rng=random.Random(7),
    )
    ingest_a = client.post("/api/sensors/ingest", json=sim_payload)
    assert ingest_a.status_code == 201
    stored_a = ingest_a.json()

    # 2. Ingest a newer reading from device B (with different soil profile)
    ingest_b = client.post(
        "/api/sensors/ingest",
        json={
            "device_id": "SIMULATED-node-b",
            "N": 25.0,
            "P": 68.0,
            "K": 77.0,
            "temperature": 20.1,
            "humidity": 15.2,
            "soil_moisture": 18.5,
            "tds": 215.0,
        },
    )
    assert ingest_b.status_code == 201
    stored_b = ingest_b.json()

    # Without device_id, uses latest overall (device B -> chickpea profile)
    pred_latest = client.post(
        "/api/predict/from-latest-sensor",
        json={
            "ph": 7.7,
            "rainfall": 85.7,
            "top_k": 5,
            "ph_source": "manual_soil_test",
            "include_geospatial_context": True,
        },
    )
    assert pred_latest.status_code == 200
    body_b = pred_latest.json()
    assert body_b["recommended_crop"] == "chickpea"
    assert len(body_b["top_recommendations"]) == 5
    probs_b = [item["probability"] for item in body_b["top_recommendations"]]
    assert probs_b == sorted(probs_b, reverse=True)
    # Soil moisture and TDS must NOT be ML input features
    assert set(body_b["validated_inputs"].keys()) == {
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
    }
    # Traceability metadata matches stored_b
    assert body_b["source_sensor_reading"]["id"] == stored_b["id"]
    assert body_b["source_sensor_reading"]["device_id"] == "SIMULATED-node-b"
    assert body_b["source_sensor_reading"]["received_at"] == stored_b["received_at"]
    assert body_b["source_sensor_reading"]["soil_moisture"] == 18.5
    assert body_b["source_sensor_reading"]["tds"] == 215.0
    # Advisory includes stored soil_moisture, tds, explicit rainfall, ph_source, and geospatial context
    assert body_b["advisory"]["status"] == "pending_domain_thresholds"
    assert body_b["advisory"]["observed_context"]["soil_moisture"] == 18.5
    assert body_b["advisory"]["observed_context"]["tds"] == 215.0
    assert body_b["advisory"]["observed_context"]["rainfall_mm"] == 85.7
    assert body_b["advisory"]["observed_context"]["ph_source"] == "manual_soil_test"
    assert "sar_water_sq_km" in body_b["advisory"]["observed_context"]

    # With device_id filter for device A (simulator reading), uses stored_a
    pred_a = client.post(
        "/api/predict/from-latest-sensor",
        json={
            "device_id": "SIMULATED-node-a",
            "ph": 6.4,
            "rainfall": 150.0,
            "include_geospatial_context": False,
        },
    )
    assert pred_a.status_code == 200
    body_a = pred_a.json()
    assert len(body_a["top_recommendations"]) == 3
    assert body_a["source_sensor_reading"]["id"] == stored_a["id"]
    assert body_a["source_sensor_reading"]["device_id"] == "SIMULATED-node-a"
    assert body_a["validated_inputs"]["N"] == sim_payload["N"]
    assert body_a["validated_inputs"]["temperature"] == sim_payload["temperature"]
    assert body_a["validated_inputs"]["ph"] == 6.4
    assert body_a["validated_inputs"]["rainfall"] == 150.0
    assert "sar_water_sq_km" not in body_a["advisory"]["observed_context"]
