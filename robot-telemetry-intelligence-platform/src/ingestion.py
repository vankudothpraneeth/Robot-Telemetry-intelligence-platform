"""Ingestion and validation pipeline.

Every record that enters the platform passes through :func:`ingest`, which

1. checks the required columns exist,
2. parses timestamps and numeric values,
3. validates robot id, topic/metric pairing, unit and physical range
   against ``src/schema.py``,
4. de-duplicates on ``(timestamp, robot_id, metric)`` keeping the first
   record, and
5. stamps provenance (``source``, ``ingested_at``) on every accepted row.

Records that fail a check are not silently dropped: they land in a
quarantine frame with a machine-readable ``quarantine_reason`` so data
quality problems stay visible and countable. Missing/non-finite values are
quarantined as ``missing_value`` — a cluster of those on one sensor is how
a sensor dropout shows up downstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .schema import METRIC_SPECS, REQUIRED_COLUMNS

# Quarantine reason codes.
REASON_MISSING_VALUE = "missing_value"
REASON_BAD_TIMESTAMP = "bad_timestamp"
REASON_MISSING_ROBOT = "missing_robot_id"
REASON_UNKNOWN_METRIC = "unknown_metric"
REASON_TOPIC_MISMATCH = "topic_mismatch"
REASON_UNIT_MISMATCH = "unit_mismatch"
REASON_OUT_OF_RANGE = "out_of_range"
REASON_DUPLICATE = "duplicate_key"


@dataclass
class IngestionResult:
    """Outcome of one ingestion run."""

    valid: pd.DataFrame        # accepted records, with provenance columns
    quarantine: pd.DataFrame   # rejected records, with quarantine_reason
    source: str
    ingested_at: datetime

    @property
    def rows_in(self) -> int:
        return len(self.valid) + len(self.quarantine)

    def summary(self) -> dict:
        reasons = (
            self.quarantine["quarantine_reason"].value_counts().to_dict()
            if len(self.quarantine) else {}
        )
        return {
            "source": self.source,
            "ingested_at": self.ingested_at.isoformat(),
            "rows_in": self.rows_in,
            "rows_valid": len(self.valid),
            "rows_quarantined": len(self.quarantine),
            "quarantine_reasons": reasons,
        }


def _empty_like(df: pd.DataFrame) -> pd.DataFrame:
    return df.iloc[0:0].copy()


def ingest(
    raw: pd.DataFrame,
    source: str = "sample",
    ingested_at: datetime | None = None,
) -> IngestionResult:
    """Validate ``raw`` telemetry and split it into valid / quarantine."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError(
            f"Telemetry data is missing required column(s): "
            f"{', '.join(missing_cols)}. Required: {', '.join(REQUIRED_COLUMNS)}."
        )

    ingested_at = ingested_at or datetime.now(timezone.utc)
    df = raw.copy()
    # Normalise optional columns so downstream code can rely on them.
    if "unit" not in df.columns:
        df["unit"] = [METRIC_SPECS[m].unit if m in METRIC_SPECS else ""
                      for m in df["metric"]]
    if "is_fault" not in df.columns:
        df["is_fault"] = False
    if "fault_type" not in df.columns:
        df["fault_type"] = "none"
    df["is_fault"] = df["is_fault"].fillna(False).astype(bool)
    df["fault_type"] = df["fault_type"].fillna("none").astype(str)
    df["robot_id"] = df["robot_id"].fillna("").astype(str).str.strip()
    df["topic"] = df["topic"].fillna("").astype(str).str.strip()
    df["metric"] = df["metric"].fillna("").astype(str).str.strip()
    df["unit"] = df["unit"].fillna("").astype(str).str.strip()

    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    numeric_value = pd.to_numeric(df["value"], errors="coerce")

    reason = pd.Series("", index=df.index, dtype=object)

    def flag(mask: pd.Series, code: str) -> None:
        reason.loc[mask & (reason == "")] = code

    flag(parsed_ts.isna(), REASON_BAD_TIMESTAMP)
    flag(df["robot_id"] == "", REASON_MISSING_ROBOT)
    flag(~df["metric"].isin(METRIC_SPECS), REASON_UNKNOWN_METRIC)

    known = df["metric"].isin(METRIC_SPECS)
    expected_topic = df["metric"].map(
        lambda m: METRIC_SPECS[m].topic if m in METRIC_SPECS else "")
    expected_unit = df["metric"].map(
        lambda m: METRIC_SPECS[m].unit if m in METRIC_SPECS else "")
    flag(known & (df["topic"] != expected_topic), REASON_TOPIC_MISMATCH)
    flag(known & (df["unit"] != "") & (df["unit"] != expected_unit),
         REASON_UNIT_MISMATCH)
    flag(numeric_value.isna() | ~np.isfinite(numeric_value.fillna(np.nan)),
         REASON_MISSING_VALUE)

    min_value = df["metric"].map(
        lambda m: METRIC_SPECS[m].min_value if m in METRIC_SPECS else -np.inf)
    max_value = df["metric"].map(
        lambda m: METRIC_SPECS[m].max_value if m in METRIC_SPECS else np.inf)
    flag(known & ((numeric_value < min_value) | (numeric_value > max_value)),
         REASON_OUT_OF_RANGE)

    df["timestamp"] = parsed_ts
    df["value"] = numeric_value.astype(float)

    # De-duplicate on the natural key among otherwise-valid records,
    # keeping the first occurrence (stable sort order = input order).
    candidate = reason == ""
    dup_mask = pd.Series(False, index=df.index)
    if candidate.any():
        dup_mask.loc[candidate] = df.loc[candidate].duplicated(
            subset=["timestamp", "robot_id", "metric"], keep="first")
    flag(dup_mask, REASON_DUPLICATE)

    valid = df[reason == ""].copy()
    quarantine = df[reason != ""].copy()
    quarantine["quarantine_reason"] = reason[reason != ""]

    valid["source"] = source
    valid["ingested_at"] = ingested_at
    quarantine["source"] = source
    quarantine["ingested_at"] = ingested_at

    keep = ["timestamp", "robot_id", "topic", "metric", "value", "unit",
            "is_fault", "fault_type", "source", "ingested_at"]
    valid = valid[keep].sort_values(
        ["timestamp", "robot_id", "metric"], kind="mergesort"
    ).reset_index(drop=True)
    quarantine = quarantine[keep + ["quarantine_reason"]].reset_index(drop=True)

    return IngestionResult(valid=valid, quarantine=quarantine,
                           source=source, ingested_at=ingested_at)
