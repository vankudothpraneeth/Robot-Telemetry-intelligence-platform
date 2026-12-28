"""End-to-end pipeline: ingest -> validate -> store -> detect -> evaluate.

This is the single entry point shared by the Streamlit dashboard, the CLI
(``scripts/run_pipeline.py``) and the tests, so every surface reports the
same numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .anomaly import DetectorConfig, detect_anomalies, evaluate_alerts
from .ingestion import IngestionResult, ingest
from .storage import TelemetryStore


@dataclass
class PipelineResult:
    ingestion: IngestionResult
    alerts: pd.DataFrame
    evaluation: dict | None      # None when the input carries no labels
    store: TelemetryStore

    def summary(self) -> dict:
        out = {
            "ingestion": self.ingestion.summary(),
            "kpis": self.store.fleet_kpis(),
            "alerts_by_severity": (
                self.alerts["severity"].value_counts().to_dict()
                if len(self.alerts) else {}
            ),
            "alerts_by_robot": (
                self.alerts["robot_id"].value_counts().to_dict()
                if len(self.alerts) else {}
            ),
        }
        if self.evaluation is not None:
            out["evaluation"] = self.evaluation
        return out


def run_pipeline(
    raw: pd.DataFrame,
    source: str = "sample",
    config: DetectorConfig = DetectorConfig(),
    db_path: str = ":memory:",
) -> PipelineResult:
    """Run the full pipeline over a raw telemetry frame."""
    ingestion = ingest(raw, source=source)
    alerts = detect_anomalies(ingestion.valid, ingestion.quarantine, config)

    store = TelemetryStore(db_path)
    store.load_ingestion(ingestion)
    store.load_alerts(alerts)

    labelled = pd.concat(
        [ingestion.valid, ingestion.quarantine], ignore_index=True)
    evaluation = None
    if labelled["is_fault"].any():
        evaluation = evaluate_alerts(alerts, labelled)

    return PipelineResult(ingestion=ingestion, alerts=alerts,
                          evaluation=evaluation, store=store)
