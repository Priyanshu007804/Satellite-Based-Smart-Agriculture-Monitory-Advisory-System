"""SQLite persistence layer for ESP32 IoT sensor readings."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from Backend.schemas import SensorIngestRequest, SensorReadingResponse


class SensorStorage:
    """Thread-safe SQLite repository for storing and retrieving sensor readings."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Create the SQLite database file and sensor_readings table if missing."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sensor_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    device_id TEXT NOT NULL,
                    recorded_at TEXT,
                    received_at TEXT NOT NULL,
                    nitrogen REAL,
                    phosphorus REAL,
                    potassium REAL,
                    temperature REAL,
                    humidity REAL,
                    soil_moisture REAL,
                    tds REAL,
                    ph REAL,
                    rainfall REAL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sensor_readings_received_at
                ON sensor_readings (received_at DESC, id DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sensor_readings_device
                ON sensor_readings (device_id, id DESC)
                """
            )
            conn.commit()
        finally:
            conn.close()

    def check_health(self) -> bool:
        """Verify SQLite connectivity and schema availability."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='sensor_readings'"
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    @staticmethod
    def _row_to_response(row: sqlite3.Row) -> SensorReadingResponse:
        notes: list[str] = []
        if row["ph"] is None:
            notes.append(
                "Soil pH was not provided by this sensor reading; pH must still be supplied "
                "explicitly when calling /api/predict."
            )

        return SensorReadingResponse(
            id=int(row["id"]),
            device_id=str(row["device_id"]),
            recorded_at=row["recorded_at"],
            received_at=str(row["received_at"]),
            N=row["nitrogen"],
            P=row["phosphorus"],
            K=row["potassium"],
            temperature=row["temperature"],
            humidity=row["humidity"],
            soil_moisture=row["soil_moisture"],
            tds=row["tds"],
            ph=row["ph"],
            rainfall=row["rainfall"],
            hardware_notes=notes,
        )

    def insert_reading(self, payload: SensorIngestRequest) -> SensorReadingResponse:
        """Insert a validated sensor reading with UTC received_at timestamp."""
        received_at = datetime.now(timezone.utc).isoformat()
        recorded_at = (
            payload.recorded_at.isoformat() if payload.recorded_at is not None else None
        )

        conn = self._connect()
        try:
            cursor = conn.execute(
                """
                INSERT INTO sensor_readings (
                    device_id, recorded_at, received_at,
                    nitrogen, phosphorus, potassium,
                    temperature, humidity, soil_moisture,
                    tds, ph, rainfall
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.device_id,
                    recorded_at,
                    received_at,
                    payload.N,
                    payload.P,
                    payload.K,
                    payload.temperature,
                    payload.humidity,
                    payload.soil_moisture,
                    payload.tds,
                    payload.ph,
                    payload.rainfall,
                ),
            )
            conn.commit()
            row_id = int(cursor.lastrowid)
            row = conn.execute(
                "SELECT * FROM sensor_readings WHERE id = ?",
                (row_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_response(row)
        finally:
            conn.close()

    def get_latest_reading(
        self, device_id: str | None = None
    ) -> SensorReadingResponse | None:
        """Retrieve the most recent sensor reading, optionally filtered by device_id."""
        conn = self._connect()
        try:
            if device_id:
                row = conn.execute(
                    """
                    SELECT * FROM sensor_readings
                    WHERE device_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (device_id.strip(),),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM sensor_readings
                    ORDER BY id DESC
                    LIMIT 1
                    """
                ).fetchone()
            if row is None:
                return None
            return self._row_to_response(row)
        finally:
            conn.close()
