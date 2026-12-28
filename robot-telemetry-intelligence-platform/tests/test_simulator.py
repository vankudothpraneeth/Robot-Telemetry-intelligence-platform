import pandas as pd

from src.schema import FAULT_TYPES, METRIC_SPECS, TOPICS
from src.simulator import generate_fleet_telemetry


def test_generation_is_deterministic():
    first = generate_fleet_telemetry(seed=42)
    second = generate_fleet_telemetry(seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_differs():
    a = generate_fleet_telemetry(seed=42)
    b = generate_fleet_telemetry(seed=7)
    assert not a["value"].equals(b["value"])


def test_fleet_shape_and_topics(sample_df):
    assert sample_df["robot_id"].nunique() >= 6
    assert set(TOPICS) <= set(sample_df["topic"].unique())
    assert set(METRIC_SPECS) <= set(sample_df["metric"].unique())


def test_all_fault_types_injected_with_labels(sample_df):
    labelled = sample_df[sample_df["is_fault"]]
    assert set(labelled["fault_type"].unique()) == set(FAULT_TYPES)
    assert len(labelled) == 510


def test_healthy_control_robots_have_no_faults(sample_df):
    for robot in ("robot_05", "robot_06"):
        assert not sample_df.loc[sample_df["robot_id"] == robot,
                                 "is_fault"].any()


def test_dropout_fault_is_missing_lidar(sample_df):
    dropout = sample_df[sample_df["fault_type"] == "sensor_dropout"]
    assert dropout["value"].isna().all()
    assert set(dropout["metric"]) == {"lidar_min_range_m",
                                      "lidar_mean_range_m"}


def test_no_corrupt_mode(sample_df):
    clean = generate_fleet_telemetry(seed=42, include_corrupt=False)
    assert len(clean) < len(sample_df)
    assert clean["metric"].isin(METRIC_SPECS).all()
