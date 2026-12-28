import pandas as pd

from src.pipeline import run_pipeline


def test_unlabelled_upload_has_no_evaluation(sample_df):
    # Uploaded telemetry from a real exporter carries no fault labels:
    # pipeline still runs, evaluation is honestly absent.
    unlabelled = sample_df.drop(columns=["is_fault", "fault_type"])
    result = run_pipeline(unlabelled, source="upload:test.csv")
    assert result.evaluation is None
    assert len(result.alerts) > 0
    summary = result.summary()
    assert "evaluation" not in summary
    assert summary["kpis"]["robots"] == 6
    result.store.close()


def test_summary_shape(pipeline_result):
    summary = pipeline_result.summary()
    assert summary["ingestion"]["rows_in"] == 23_774
    assert summary["evaluation"]["f1"] >= 0.92
    assert sum(summary["alerts_by_robot"].values()) == \
        len(pipeline_result.alerts)


def test_csv_round_trip_matches_direct(sample_df, tmp_path):
    path = tmp_path / "telemetry.csv"
    sample_df.to_csv(path, index=False)
    direct = run_pipeline(sample_df, source="direct")
    via_csv = run_pipeline(pd.read_csv(path), source="csv")
    assert direct.evaluation == via_csv.evaluation
    direct.store.close()
    via_csv.store.close()
