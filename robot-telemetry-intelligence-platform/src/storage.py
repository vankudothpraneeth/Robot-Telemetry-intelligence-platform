"""DuckDB storage layer.

Validated telemetry, quarantined records, alerts and ingestion-run
provenance land in DuckDB tables so the dashboard (and any downstream
consumer) queries SQL instead of re-scanning CSVs:

- ``telemetry``      accepted records with provenance columns
- ``quarantine``     rejected records with ``quarantine_reason``
- ``alerts``         detector output, one row per flagged record
- ``ingestion_runs`` one row per ingestion: source, time, row counts

Works in-memory by default (dashboard, tests) or against a ``.duckdb``
file path (CLI pipeline, persistence across runs).
"""

from __future__ import annotations

import duckdb
import pandas as pd

from .ingestion import IngestionResult


class TelemetryStore:
    """Thin, explicit wrapper around a DuckDB connection."""

    def __init__(self, path: str = ":memory:") -> None:
        self._con = duckdb.connect(path)
        self._create_tables()

    def _create_tables(self) -> None:
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS telemetry (
                timestamp TIMESTAMPTZ, robot_id VARCHAR, topic VARCHAR,
                metric VARCHAR, value DOUBLE, unit VARCHAR,
                is_fault BOOLEAN, fault_type VARCHAR,
                source VARCHAR, ingested_at TIMESTAMPTZ
            )""")
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS quarantine (
                timestamp TIMESTAMPTZ, robot_id VARCHAR, topic VARCHAR,
                metric VARCHAR, value DOUBLE, unit VARCHAR,
                is_fault BOOLEAN, fault_type VARCHAR,
                source VARCHAR, ingested_at TIMESTAMPTZ,
                quarantine_reason VARCHAR
            )""")
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                timestamp TIMESTAMPTZ, robot_id VARCHAR, topic VARCHAR,
                metric VARCHAR, value DOUBLE, methods VARCHAR,
                score DOUBLE, severity VARCHAR,
                is_fault BOOLEAN, fault_type VARCHAR
            )""")
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_runs (
                source VARCHAR, ingested_at TIMESTAMPTZ,
                rows_in BIGINT, rows_valid BIGINT, rows_quarantined BIGINT
            )""")

    # -- writes ---------------------------------------------------------
    def load_ingestion(self, result: IngestionResult) -> None:
        """Persist one ingestion result and its provenance row."""
        if len(result.valid):
            self._con.register("_valid", result.valid)
            self._con.execute("INSERT INTO telemetry SELECT * FROM _valid")
            self._con.unregister("_valid")
        if len(result.quarantine):
            self._con.register("_quarantine", result.quarantine)
            self._con.execute(
                "INSERT INTO quarantine SELECT * FROM _quarantine")
            self._con.unregister("_quarantine")
        self._con.execute(
            "INSERT INTO ingestion_runs VALUES (?, ?, ?, ?, ?)",
            [result.source, result.ingested_at, result.rows_in,
             len(result.valid), len(result.quarantine)],
        )

    def load_alerts(self, alerts: pd.DataFrame) -> None:
        if len(alerts):
            self._con.register("_alerts", alerts)
            self._con.execute("INSERT INTO alerts SELECT * FROM _alerts")
            self._con.unregister("_alerts")

    # -- reads ----------------------------------------------------------
    def query(self, sql: str, params: list | None = None) -> pd.DataFrame:
        """Run a read query and return a DataFrame."""
        return self._con.execute(sql, params or []).fetchdf()

    def fleet_kpis(self) -> dict:
        """Headline fleet numbers for the dashboard."""
        row = self.query("""
            SELECT
                (SELECT COUNT(DISTINCT robot_id) FROM telemetry) AS robots,
                (SELECT COUNT(*) FROM telemetry) AS records_valid,
                (SELECT COUNT(*) FROM quarantine) AS records_quarantined,
                (SELECT COUNT(*) FROM alerts) AS alerts,
                (SELECT COUNT(*) FROM alerts WHERE severity = 'critical')
                    AS critical_alerts,
                (SELECT COUNT(DISTINCT robot_id) FROM alerts
                 WHERE severity = 'critical') AS robots_critical
        """).iloc[0]
        kpis = {key: int(row[key]) for key in row.index}
        robots = kpis["robots"]
        kpis["fleet_health_pct"] = (
            round(100.0 * (robots - kpis["robots_critical"]) / robots, 1)
            if robots else 0.0
        )
        return kpis

    def latest_metric_by_robot(self, metric: str) -> pd.DataFrame:
        """Most recent value of ``metric`` for every robot."""
        return self.query("""
            SELECT robot_id, arg_max(value, timestamp) AS value,
                   MAX(timestamp) AS timestamp
            FROM telemetry WHERE metric = ?
            GROUP BY robot_id ORDER BY robot_id
        """, [metric])

    def metric_series(self, robot_id: str, metric: str) -> pd.DataFrame:
        """Full time series for one robot + metric (drill-down chart)."""
        return self.query("""
            SELECT timestamp, value, is_fault, fault_type
            FROM telemetry
            WHERE robot_id = ? AND metric = ?
            ORDER BY timestamp
        """, [robot_id, metric])

    def alerts_table(self, severity: str | None = None,
                     robot_id: str | None = None) -> pd.DataFrame:
        clauses, params = [], []
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if robot_id:
            clauses.append("robot_id = ?")
            params.append(robot_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return self.query(
            f"SELECT * FROM alerts {where} ORDER BY timestamp, robot_id",
            params)

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> "TelemetryStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
