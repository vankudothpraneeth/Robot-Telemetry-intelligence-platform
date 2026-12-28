import numpy as np
import pandas as pd
import pytest

from src.ingestion import ingest


def _row(**overrides):
    row = {
        "timestamp": "2026-01-05T08:00:00Z",
        "robot_id": "robot_01",
        "topic": "/battery_state",
        "metric": "battery_percent",
        "value": 90.0,
        "unit": "%",
    }
    row.update(overrides)
    return row


def test_valid_record_accepted_with_provenance():
    result = ingest(pd.DataFrame([_row()]), source="unit-test")
    assert len(result.valid) == 1
    assert len(result.quarantine) == 0
    assert result.valid.iloc[0]["source"] == "unit-test"
    assert pd.notna(result.valid.iloc[0]["ingested_at"])


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="missing required column"):
        ingest(pd.DataFrame([{"timestamp": "2026-01-05T08:00:00Z"}]))


@pytest.mark.parametrize("overrides,reason", [
    ({"value": 150.0}, "out_of_range"),
    ({"value": np.nan}, "missing_value"),
    ({"value": "not-a-number"}, "missing_value"),
    ({"robot_id": ""}, "missing_robot_id"),
    ({"metric": "camera_fps", "topic": "/camera"}, "unknown_metric"),
    ({"topic": "/scan"}, "topic_mismatch"),
    ({"unit": "degF"}, "unit_mismatch"),
    ({"timestamp": "not-a-time"}, "bad_timestamp"),
])
def test_bad_records_quarantined_with_reason(overrides, reason):
    result = ingest(pd.DataFrame([_row(**overrides)]))
    assert len(result.valid) == 0
    assert result.quarantine.iloc[0]["quarantine_reason"] == reason


def test_duplicates_quarantined_keep_first():
    rows = [_row(value=90.0), _row(value=91.0),
            _row(timestamp="2026-01-05T08:00:30Z", value=89.0)]
    result = ingest(pd.DataFrame(rows))
    assert len(result.valid) == 2
    assert result.valid.iloc[0]["value"] == 90.0  # first wins
    assert result.quarantine.iloc[0]["quarantine_reason"] == "duplicate_key"


def test_optional_columns_defaulted():
    df = pd.DataFrame([_row()]).drop(columns=["unit"])
    result = ingest(df)
    assert result.valid.iloc[0]["unit"] == "%"
    assert result.valid.iloc[0]["is_fault"] == False  # noqa: E712
    assert result.valid.iloc[0]["fault_type"] == "none"


def test_sample_quarantine_breakdown(pipeline_result):
    summary = pipeline_result.ingestion.summary()
    assert summary["rows_in"] == 23_774
    assert summary["rows_valid"] == 23_700
    assert summary["rows_quarantined"] == 74
    reasons = summary["quarantine_reasons"]
    assert reasons["missing_value"] == 60       # lidar dropout
    assert reasons["out_of_range"] == 6
    assert reasons["duplicate_key"] == 3
    assert reasons["unknown_metric"] == 3
    assert reasons["unit_mismatch"] == 1
    assert reasons["missing_robot_id"] == 1


def test_no_valid_record_out_of_range(pipeline_result):
    from src.schema import METRIC_SPECS
    valid = pipeline_result.ingestion.valid
    for metric, group in valid.groupby("metric"):
        spec = METRIC_SPECS[metric]
        assert group["value"].between(spec.min_value, spec.max_value).all()
        assert group["value"].notna().all()
