"""Converter tests for the ROS 2 adapter.

These test only the pure message->record conversion functions with
duck-typed fake messages. The live rclpy node itself is NOT tested —
there is no ROS 2 in this environment (see src/ros2_adapter.py).
"""

import math
from types import SimpleNamespace

import pytest

from src import ros2_adapter as adapter


def test_battery_state_conversion_scales_percentage():
    msg = SimpleNamespace(percentage=0.87, voltage=24.1)
    records = adapter.battery_state_to_records(msg, "robot_01")
    by_metric = {r["metric"]: r for r in records}
    assert by_metric["battery_percent"]["value"] == pytest.approx(87.0)
    assert by_metric["battery_voltage_v"]["value"] == 24.1
    assert all(r["topic"] == "/battery_state" for r in records)


def test_joint_state_conversion():
    msg = SimpleNamespace(position=[0.4, -0.2], velocity=[0.01])
    records = adapter.joint_state_to_records(msg, "robot_02")
    assert [r["metric"] for r in records] == [
        "joint_1_position_rad", "joint_2_position_rad",
        "joint_1_velocity_rad_s"]


def test_laser_scan_summary_ignores_invalid_ranges():
    msg = SimpleNamespace(ranges=[1.0, 2.0, float("inf"), 0.01, 3.0],
                          range_min=0.1, range_max=10.0)
    records = adapter.laser_scan_to_records(msg, "robot_01")
    by_metric = {r["metric"]: r["value"] for r in records}
    assert by_metric["lidar_min_range_m"] == 1.0
    assert by_metric["lidar_mean_range_m"] == pytest.approx(2.0)


def test_dead_lidar_produces_nan_for_dropout_quarantine():
    msg = SimpleNamespace(ranges=[float("inf")] * 5,
                          range_min=0.1, range_max=10.0)
    records = adapter.laser_scan_to_records(msg, "robot_01")
    assert all(math.isnan(r["value"]) for r in records)


def test_adapter_without_ros2_fails_clearly():
    # rclpy is absent in the test environment; if it were present this
    # would try to spin a node, so only assert in its absence.
    try:
        import rclpy  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="rclpy.*not available"):
            adapter.run_adapter(["robot_01"], "unused.csv")
