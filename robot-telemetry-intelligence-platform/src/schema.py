"""Telemetry schema: ROS 2-style topics, metrics, units and valid ranges.

The platform stores telemetry in tidy/long form — one row per metric
observation — which mirrors how ROS 2 topic messages are flattened by
recorders such as rosbag2 / MCAP exporters before landing in a data platform.

Columns
-------
timestamp   ISO-8601 timestamp of the observation (UTC)
robot_id    Fleet member identifier, e.g. ``robot_01``
topic       ROS 2-style topic the observation came from, e.g. ``/battery_state``
metric      Metric name within the topic, e.g. ``battery_percent``
value       Numeric observation value (float)
unit        Engineering unit, must match the schema for the metric
is_fault    (optional, labelled data only) ground-truth fault label
fault_type  (optional, labelled data only) injected fault type or ``none``
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MetricSpec:
    """One metric on one topic, with its unit and physically valid range."""

    topic: str
    metric: str
    unit: str
    min_value: float
    max_value: float
    # How statistical anomaly detection treats this metric:
    #   "level" - value vs trailing baseline (temperatures, joints, lidar)
    #   "rate"  - per-step rate of change vs baseline rate (battery: a
    #             drain fault is a rate anomaly, and the lost charge never
    #             comes back, so level alerting would fire forever after)
    #   "none"  - charted only (cumulative odometry position)
    detect_mode: str = "level"
    # Absolute safety limits (hard rules layered on top of the statistics).
    safety_low: float | None = None
    safety_high: float | None = None


METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("/battery_state", "battery_percent", "%", 0.0, 100.0,
               safety_low=25.0, detect_mode="rate"),
    MetricSpec("/battery_state", "battery_voltage_v", "V", 18.0, 30.0,
               safety_low=21.5, detect_mode="rate"),
    MetricSpec("/motor_temperature", "motor_1_temp_c", "degC", -10.0, 120.0,
               safety_high=78.0),
    MetricSpec("/motor_temperature", "motor_2_temp_c", "degC", -10.0, 120.0,
               safety_high=78.0),
    MetricSpec("/joint_states", "joint_1_position_rad", "rad", -3.14, 3.14,
               safety_high=2.6, safety_low=-2.6),
    MetricSpec("/joint_states", "joint_2_position_rad", "rad", -3.14, 3.14,
               safety_high=2.6, safety_low=-2.6),
    MetricSpec("/joint_states", "joint_1_velocity_rad_s", "rad/s", -3.0, 3.0),
    MetricSpec("/scan", "lidar_min_range_m", "m", 0.05, 30.0,
               safety_low=0.25),
    MetricSpec("/scan", "lidar_mean_range_m", "m", 0.05, 30.0),
    MetricSpec("/odom", "odom_linear_velocity_m_s", "m/s", -2.0, 2.0),
    MetricSpec("/odom", "odom_x_m", "m", -10000.0, 10000.0, detect_mode="none"),
)

METRIC_SPECS: dict[str, MetricSpec] = {spec.metric: spec for spec in METRICS}
TOPICS: tuple[str, ...] = tuple(dict.fromkeys(spec.topic for spec in METRICS))

REQUIRED_COLUMNS: tuple[str, ...] = (
    "timestamp", "robot_id", "topic", "metric", "value",
)
OPTIONAL_COLUMNS: tuple[str, ...] = ("unit", "is_fault", "fault_type")

FAULT_TYPES: tuple[str, ...] = (
    "overheating",
    "battery_drain_anomaly",
    "joint_drift",
    "sensor_dropout",
)
