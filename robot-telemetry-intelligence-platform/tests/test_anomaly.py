import numpy as np
import pandas as pd

from src.anomaly import DetectorConfig, detect_anomalies, evaluate_alerts
from src.ingestion import ingest
from src.pipeline import run_pipeline
from src.simulator import generate_fleet_telemetry


def test_measured_metrics_on_labelled_sample(pipeline_result):
    ev = pipeline_result.evaluation
    assert ev["fault_records"] == 510
    # Measured on the shipped sample (seed 42); bounds leave headroom for
    # platform float differences while still catching regressions.
    assert ev["precision"] >= 0.90
    assert ev["recall"] >= 0.93
    assert ev["f1"] >= 0.92
    assert ev["per_fault_type"]["sensor_dropout"]["recall"] == 1.0
    for fault_type, stats in ev["per_fault_type"].items():
        assert stats["recall"] >= 0.85, fault_type


def test_metrics_hold_across_seeds():
    # Guards against thresholds overfit to seed 42.
    for seed in (1, 7, 123):
        result = run_pipeline(generate_fleet_telemetry(seed=seed))
        assert result.evaluation["f1"] >= 0.90, seed
        result.store.close()


def test_healthy_robots_raise_almost_no_alerts(pipeline_result):
    alerts = pipeline_result.alerts
    healthy = alerts[alerts["robot_id"].isin(["robot_05", "robot_06"])]
    assert len(healthy) <= 5


def test_alerts_carry_methods_and_severity(pipeline_result):
    alerts = pipeline_result.alerts
    assert alerts["methods"].str.len().gt(0).all()
    assert set(alerts["severity"]) <= {"critical", "warning"}
    dropout = alerts[alerts["methods"] == "sensor_dropout"]
    assert len(dropout) == 60
    assert (dropout["severity"] == "critical").all()


def test_sustained_fault_keeps_alerting(pipeline_result):
    # Baseline-contamination guard: overheating alerts must span the
    # fault window, not stop once the hot temperature becomes "normal".
    alerts = pipeline_result.alerts
    hot = alerts[(alerts["robot_id"] == "robot_02")
                 & (alerts["metric"] == "motor_1_temp_c")]
    assert len(hot) >= 50  # of 60 fault records


def _series_frame(values, metric="motor_1_temp_c",
                  topic="/motor_temperature", unit="degC"):
    timestamps = pd.date_range("2026-01-05T08:00:00Z", periods=len(values),
                               freq="30s", tz="UTC")
    return pd.DataFrame({
        "timestamp": timestamps, "robot_id": "robot_01", "topic": topic,
        "metric": metric, "value": values, "unit": unit,
    })


def test_step_change_detected_and_recovery_not_flagged_forever():
    rng = np.random.default_rng(0)
    values = np.concatenate([
        55 + rng.normal(0, 0.5, 80),      # healthy baseline
        85 + rng.normal(0, 0.5, 40),      # sustained overheating
        55 + rng.normal(0, 0.5, 80),      # recovered
    ])
    ingestion = ingest(_series_frame(values))
    alerts = detect_anomalies(ingestion.valid, ingestion.quarantine)
    fault_alerts = alerts[(alerts["timestamp"]
                           >= "2026-01-05T08:40:00Z")
                          & (alerts["timestamp"] < "2026-01-05T09:00:00Z")]
    recovery_alerts = alerts[alerts["timestamp"] >= "2026-01-05T09:00:00Z"]
    assert len(fault_alerts) >= 35
    assert len(recovery_alerts) <= 3


def test_battery_rate_anomaly_detected():
    rng = np.random.default_rng(0)
    normal = 95 - 0.033 * np.arange(100) + rng.normal(0, 0.04, 100)
    draining = normal[-1] - 0.28 * np.arange(1, 61) \
        + rng.normal(0, 0.04, 60)
    values = np.concatenate([normal, draining])
    ingestion = ingest(_series_frame(
        values, metric="battery_percent", topic="/battery_state", unit="%"))
    alerts = detect_anomalies(ingestion.valid, ingestion.quarantine)
    assert alerts["methods"].str.contains("rate_zscore").sum() >= 50


def test_evaluate_alerts_math():
    labelled = pd.DataFrame({
        "timestamp": pd.to_datetime(
            ["2026-01-05T08:00:00Z", "2026-01-05T08:00:30Z",
             "2026-01-05T08:01:00Z"], utc=True),
        "robot_id": ["robot_01"] * 3,
        "metric": ["motor_1_temp_c"] * 3,
        "is_fault": [True, True, False],
        "fault_type": ["overheating", "overheating", "none"],
    })
    alerts = labelled.iloc[[0, 2]].copy()  # 1 TP, 1 FP, 1 FN
    ev = evaluate_alerts(alerts, labelled)
    assert (ev["true_positives"], ev["false_positives"],
            ev["false_negatives"]) == (1, 1, 1)
    assert ev["precision"] == 0.5 and ev["recall"] == 0.5
    assert ev["f1"] == 0.5


def test_stricter_threshold_reduces_alerts(pipeline_result):
    ingestion = pipeline_result.ingestion
    strict = detect_anomalies(
        ingestion.valid, ingestion.quarantine,
        DetectorConfig(z_threshold=1000.0, rate_z_threshold=1000.0,
                       iqr_factor=1000.0))
    assert len(strict) < len(pipeline_result.alerts)
    # Safety-limit and dropout alerts survive any statistical threshold.
    assert strict["methods"].str.contains("safety_limit").any()
    assert (strict["methods"] == "sensor_dropout").sum() == 60
