"""Dashboard data preparation — pure functions, no Streamlit imports.

Keeping chart/KPI preparation out of ``app.py`` means it is unit-testable
without a browser, and the Streamlit layer stays a thin view.
"""

from __future__ import annotations

import pandas as pd

from .pipeline import PipelineResult
from .schema import METRICS


def robot_options(result: PipelineResult) -> list[str]:
    return sorted(result.ingestion.valid["robot_id"].unique().tolist())


def metric_options() -> list[str]:
    return [spec.metric for spec in METRICS]


def kpi_cards(result: PipelineResult) -> dict:
    """Numbers shown as KPI cards at the top of the dashboard."""
    kpis = result.store.fleet_kpis()
    latest_battery = result.store.latest_metric_by_robot("battery_percent")
    kpis["mean_latest_battery_pct"] = (
        round(float(latest_battery["value"].mean()), 1)
        if len(latest_battery) else None
    )
    max_temp = result.store.query("""
        SELECT MAX(value) AS v FROM telemetry
        WHERE metric IN ('motor_1_temp_c', 'motor_2_temp_c')
    """).iloc[0]["v"]
    kpis["max_motor_temp_c"] = (
        round(float(max_temp), 1) if pd.notna(max_temp) else None)
    return kpis


def drilldown_series(
    result: PipelineResult, robot_id: str, metric: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(series, alerts-for-series) for the per-robot/topic drill-down."""
    series = result.store.metric_series(robot_id, metric)
    alerts = result.alerts[
        (result.alerts["robot_id"] == robot_id)
        & (result.alerts["metric"] == metric)
    ] if len(result.alerts) else result.alerts
    return series, alerts


def alerts_by_robot(result: PipelineResult) -> pd.DataFrame:
    if not len(result.alerts):
        return pd.DataFrame(columns=["robot_id", "severity", "alerts"])
    return (
        result.alerts.groupby(["robot_id", "severity"]).size()
        .rename("alerts").reset_index()
        .sort_values(["robot_id", "severity"])
    )


def quarantine_reasons(result: PipelineResult) -> pd.DataFrame:
    quarantine = result.ingestion.quarantine
    if not len(quarantine):
        return pd.DataFrame(columns=["quarantine_reason", "records"])
    return (
        quarantine["quarantine_reason"].value_counts()
        .rename_axis("quarantine_reason").rename("records").reset_index()
    )


def latest_battery(result: PipelineResult) -> pd.DataFrame:
    return result.store.latest_metric_by_robot("battery_percent")


def evaluation_frame(evaluation: dict) -> pd.DataFrame:
    """Per-fault-type recall as a tidy frame for display."""
    rows = [
        {"fault_type": fault_type, **stats}
        for fault_type, stats in evaluation["per_fault_type"].items()
    ]
    return pd.DataFrame(rows).sort_values("fault_type").reset_index(drop=True)
