"""Deterministic simulated ROS 2-style telemetry for a small robot fleet.

The simulator emits tidy/long telemetry (see ``src/schema.py``) for a fleet
of robots over a few hours, with labelled faults injected into known
windows so anomaly detection can be *evaluated* against ground truth
instead of eyeballed:

=========================  ==========  =====================================
Fault                      Robot       Signal
=========================  ==========  =====================================
``sensor_dropout``         robot_01    lidar values missing (NaN)
``overheating``            robot_02    both motor temperatures ramp up
``battery_drain_anomaly``  robot_03    battery drains ~8x faster than normal
``joint_drift``            robot_04    joint_1 position offset ramps and holds
=========================  ==========  =====================================

robot_05 and robot_06 stay healthy as controls. A handful of deliberately
corrupt records (out-of-range values, unknown metric, duplicate keys) are
also injected so the ingestion/quarantine path is exercised by the sample
data; those are data-quality defects, *not* labelled robot faults.

Generation is fully seeded: the same seed always produces byte-identical
output, which the test suite asserts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import METRIC_SPECS

DEFAULT_SEED = 42
DEFAULT_ROBOTS = 6
DEFAULT_STEPS = 360          # 360 x 30 s = 3 hours
STEP_SECONDS = 30
START_TIME = "2026-01-05T08:00:00Z"

# Fault windows as (start_step, end_step_exclusive) per robot/fault.
FAULT_WINDOWS: dict[str, tuple[str, int, int]] = {
    # robot_id: (fault_type, start_step, end_step)
    "robot_01": ("sensor_dropout", 200, 230),
    "robot_02": ("overheating", 150, 210),
    "robot_03": ("battery_drain_anomaly", 120, 240),
    "robot_04": ("joint_drift", 180, 270),
}

N_CORRUPT_RECORDS = 14


def _robot_series(rng: np.random.Generator, steps: int, robot_index: int) -> dict[str, np.ndarray]:
    """Generate one robot's healthy metric series (before fault injection)."""
    t = np.arange(steps, dtype=float)
    phase = rng.uniform(0, 2 * np.pi)

    # Battery: slow, roughly linear drain (~4 %/hour) plus small noise.
    start_pct = 94.0 - 1.5 * robot_index + rng.uniform(-1.0, 1.0)
    battery = start_pct - (4.0 / 120.0) * t + rng.normal(0, 0.04, steps)
    voltage = 20.8 + 0.05 * battery + rng.normal(0, 0.004, steps)

    # Motor temperature: warm baseline with a slow load cycle.
    load = np.sin(2 * np.pi * t / 240.0 + phase)
    motor_1 = 54.0 + 4.0 * load + rng.normal(0, 0.7, steps)
    motor_2 = 52.0 + 4.0 * np.sin(2 * np.pi * t / 240.0 + phase + 0.4) \
        + rng.normal(0, 0.7, steps)

    # Joints: slow, quasi-static arm trajectory (pose changes over minutes).
    joint_1 = 0.35 + 0.10 * np.sin(2 * np.pi * t / 420.0 + phase) \
        + rng.normal(0, 0.01, steps)
    joint_2 = -0.25 + 0.10 * np.cos(2 * np.pi * t / 380.0 + phase) \
        + rng.normal(0, 0.01, steps)
    joint_1_vel = np.gradient(joint_1) * (60.0 / STEP_SECONDS) \
        + rng.normal(0, 0.002, steps)

    # Lidar summary (from /scan): nearest obstacle and mean range.
    lidar_min = 1.35 + 0.35 * np.sin(2 * np.pi * t / 180.0 + phase) \
        + rng.normal(0, 0.04, steps)
    lidar_mean = 4.6 + 0.7 * np.sin(2 * np.pi * t / 200.0 + phase + 1.0) \
        + rng.normal(0, 0.08, steps)

    # Odometry: patrol speed and cumulative x position.
    velocity = 0.45 + 0.10 * np.sin(2 * np.pi * t / 150.0 + phase) \
        + rng.normal(0, 0.02, steps)
    odom_x = np.cumsum(velocity) * STEP_SECONDS

    return {
        "battery_percent": battery,
        "battery_voltage_v": voltage,
        "motor_1_temp_c": motor_1,
        "motor_2_temp_c": motor_2,
        "joint_1_position_rad": joint_1,
        "joint_2_position_rad": joint_2,
        "joint_1_velocity_rad_s": joint_1_vel,
        "lidar_min_range_m": np.clip(lidar_min, 0.1, None),
        "lidar_mean_range_m": lidar_mean,
        "odom_linear_velocity_m_s": velocity,
        "odom_x_m": odom_x,
    }


def _inject_faults(
    series: dict[str, np.ndarray], robot_id: str, steps: int
) -> dict[str, np.ndarray]:
    """Return per-metric boolean fault masks, mutating ``series`` in place."""
    masks = {metric: np.zeros(steps, dtype=bool) for metric in series}
    if robot_id not in FAULT_WINDOWS:
        return masks

    fault_type, start, end = FAULT_WINDOWS[robot_id]
    window = np.arange(start, min(end, steps))
    if len(window) == 0:
        return masks
    ramp = np.minimum(1.0, (window - start + 1) / 12.0)  # ~6 min ramp-in

    if fault_type == "sensor_dropout":
        for metric in ("lidar_min_range_m", "lidar_mean_range_m"):
            series[metric][window] = np.nan
            masks[metric][window] = True

    elif fault_type == "overheating":
        # +30 degC on motor 1, +26 degC on motor 2, ramped then held.
        series["motor_1_temp_c"][window] += 30.0 * ramp
        series["motor_2_temp_c"][window] += 26.0 * ramp
        masks["motor_1_temp_c"][window] = True
        masks["motor_2_temp_c"][window] = True

    elif fault_type == "battery_drain_anomaly":
        # Extra drain of 0.25 %/step (~30 %/hour) accumulating over the
        # window; voltage follows the depressed charge level. The lost
        # charge does not come back when the fault ends, so the offset
        # persists after the window (only the window itself is labelled).
        extra = np.cumsum(np.full(len(window), 0.25))
        series["battery_percent"][window] -= extra
        series["battery_voltage_v"][window] -= 0.05 * extra
        after = np.arange(window[-1] + 1, steps)
        series["battery_percent"][after] -= extra[-1]
        series["battery_voltage_v"][after] -= 0.05 * extra[-1]
        masks["battery_percent"][window] = True
        masks["battery_voltage_v"][window] = True

    elif fault_type == "joint_drift":
        # Encoder drift: reported joint_1 position offsets by up to
        # +0.55 rad and holds there for the rest of the window.
        series["joint_1_position_rad"][window] += 0.55 * ramp
        masks["joint_1_position_rad"][window] = True

    return masks


def _corrupt_records(rng: np.random.Generator, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """A few deliberately broken records to exercise quarantine.

    These are data-quality defects (bad export, sentinel values, duplicated
    rows), not robot faults, so they carry ``is_fault=False``.
    """
    rows = []
    # Out-of-range / sentinel values.
    bad_values = [
        ("robot_05", "/battery_state", "battery_percent", 150.0, "%"),
        ("robot_06", "/battery_state", "battery_percent", -5.0, "%"),
        ("robot_05", "/motor_temperature", "motor_1_temp_c", -999.0, "degC"),
        ("robot_06", "/scan", "lidar_min_range_m", 0.0, "m"),
        ("robot_05", "/joint_states", "joint_1_position_rad", 9.99, "rad"),
        ("robot_06", "/battery_state", "battery_voltage_v", 240.0, "V"),
    ]
    for i, (robot, topic, metric, value, unit) in enumerate(bad_values):
        rows.append({
            "timestamp": timestamps[30 + 17 * i], "robot_id": robot,
            "topic": topic, "metric": metric, "value": value, "unit": unit,
            "is_fault": False, "fault_type": "none",
        })
    # Unknown metric / wrong topic pairing.
    for i in range(3):
        rows.append({
            "timestamp": timestamps[60 + 40 * i], "robot_id": "robot_05",
            "topic": "/camera", "metric": "camera_fps", "value": 30.0,
            "unit": "fps", "is_fault": False, "fault_type": "none",
        })
    # Unit mismatch.
    rows.append({
        "timestamp": timestamps[90], "robot_id": "robot_06",
        "topic": "/motor_temperature", "metric": "motor_2_temp_c",
        "value": 131.0, "unit": "degF", "is_fault": False,
        "fault_type": "none",
    })
    # Missing robot id.
    rows.append({
        "timestamp": timestamps[110], "robot_id": "",
        "topic": "/battery_state", "metric": "battery_percent",
        "value": 88.0, "unit": "%", "is_fault": False, "fault_type": "none",
    })
    # Duplicates of otherwise-valid keys (appended after generation below
    # would need real rows; instead duplicate a corrupt-free key by
    # re-emitting an existing healthy observation is done in generate()).
    _ = rng  # corrupt set is fixed so counts are stable across seeds
    return pd.DataFrame(rows)


def generate_fleet_telemetry(
    seed: int = DEFAULT_SEED,
    n_robots: int = DEFAULT_ROBOTS,
    steps: int = DEFAULT_STEPS,
    include_corrupt: bool = True,
) -> pd.DataFrame:
    """Generate the labelled fleet telemetry dataset.

    Deterministic for a given ``seed``. Returns a tidy DataFrame with the
    columns described in ``src/schema.py``, sorted by timestamp/robot/metric.
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(START_TIME, periods=steps,
                               freq=f"{STEP_SECONDS}s", tz="UTC")
    frames: list[pd.DataFrame] = []

    for index in range(n_robots):
        robot_id = f"robot_{index + 1:02d}"
        series = _robot_series(rng, steps, index)
        masks = _inject_faults(series, robot_id, steps)
        fault_type = FAULT_WINDOWS.get(robot_id, ("none", 0, 0))[0]

        for metric, values in series.items():
            spec = METRIC_SPECS[metric]
            is_fault = masks[metric]
            frames.append(pd.DataFrame({
                "timestamp": timestamps,
                "robot_id": robot_id,
                "topic": spec.topic,
                "metric": metric,
                "value": np.round(values, 4),
                "unit": spec.unit,
                "is_fault": is_fault,
                "fault_type": np.where(is_fault, fault_type, "none"),
            }))

    df = pd.concat(frames, ignore_index=True)

    if include_corrupt:
        corrupt = _corrupt_records(rng, timestamps)
        # Three exact-key duplicates of healthy rows (same timestamp, robot
        # and metric as existing records) to exercise de-duplication.
        dup_keys = df[(df["robot_id"] == "robot_05")
                      & (df["metric"] == "battery_percent")].iloc[[10, 50, 90]]
        df = pd.concat([df, corrupt, dup_keys], ignore_index=True)

    df = df.sort_values(["timestamp", "robot_id", "metric"],
                        kind="mergesort").reset_index(drop=True)
    return df
