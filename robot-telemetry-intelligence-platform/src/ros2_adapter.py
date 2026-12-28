"""Optional ROS 2 (rclpy) adapter — maps live topics into the platform schema.

.. warning::
    **This module is NOT tested.** The build/CI environment has no ROS 2
    installation, so nothing here has been run against a real robot or a
    real ``rclpy``. It is written against the documented ``rclpy`` API and
    the standard message types (``sensor_msgs/BatteryState``,
    ``sensor_msgs/JointState``, ``sensor_msgs/LaserScan``,
    ``nav_msgs/Odometry``) so it can be dropped onto a ROS 2 machine, but
    treat it as a starting point to validate on hardware — not as verified
    code. The rest of the platform (simulator, ingestion, detection,
    dashboard) does not depend on it.

Design
------
``rclpy`` is imported lazily inside :func:`run_adapter`, so importing this
module on a machine without ROS 2 is harmless — it only fails, with a clear
message, if you actually try to start the adapter. Message-to-record
conversion functions are pure Python (duck-typed on message attributes) and
produce the same tidy rows the simulator emits, so live data flows through
the identical ingestion/validation/detection pipeline.

Topic mapping (per robot namespace, e.g. ``/robot_01/...``):

==========================  ==============================================
ROS 2 topic                 Metrics produced
==========================  ==============================================
``battery_state``           battery_percent, battery_voltage_v
``joint_states``            joint_1/2_position_rad, joint_1_velocity_rad_s
``scan``                    lidar_min_range_m, lidar_mean_range_m
``odom``                    odom_linear_velocity_m_s, odom_x_m
``motor_temperature``       motor_1/2_temp_c (custom Float32MultiArray)
==========================  ==============================================

Usage on a ROS 2 machine (Humble/Jazzy)::

    source /opt/ros/$ROS_DISTRO/setup.bash
    python -m src.ros2_adapter --robots robot_01 robot_02 --out live.csv

That writes collected records to CSV in the platform schema; upload the
CSV in the dashboard or run ``scripts/run_pipeline.py --input live.csv``.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record(robot_id: str, topic: str, metric: str, value: float,
            unit: str, timestamp: str | None = None) -> dict:
    return {
        "timestamp": timestamp or _now_iso(),
        "robot_id": robot_id,
        "topic": topic,
        "metric": metric,
        "value": float(value),
        "unit": unit,
        "is_fault": False,
        "fault_type": "none",
    }


# --- Pure message converters (duck-typed; no rclpy needed to import) -----

def battery_state_to_records(msg, robot_id: str) -> list[dict]:
    """sensor_msgs/BatteryState -> battery_percent / battery_voltage_v.

    Note: BatteryState.percentage is 0.0-1.0 in ROS 2; the platform schema
    uses 0-100, hence the scaling.
    """
    return [
        _record(robot_id, "/battery_state", "battery_percent",
                msg.percentage * 100.0, "%"),
        _record(robot_id, "/battery_state", "battery_voltage_v",
                msg.voltage, "V"),
    ]


def joint_state_to_records(msg, robot_id: str) -> list[dict]:
    """sensor_msgs/JointState -> joint positions / velocity (first joints)."""
    records = []
    if len(msg.position) > 0:
        records.append(_record(robot_id, "/joint_states",
                               "joint_1_position_rad", msg.position[0], "rad"))
    if len(msg.position) > 1:
        records.append(_record(robot_id, "/joint_states",
                               "joint_2_position_rad", msg.position[1], "rad"))
    if len(msg.velocity) > 0:
        records.append(_record(robot_id, "/joint_states",
                               "joint_1_velocity_rad_s", msg.velocity[0],
                               "rad/s"))
    return records


def laser_scan_to_records(msg, robot_id: str) -> list[dict]:
    """sensor_msgs/LaserScan -> lidar min/mean range summary.

    Only finite ranges inside [range_min, range_max] are summarised; an
    all-invalid scan produces NaN values, which ingestion quarantines as a
    sensor dropout — exactly the behaviour wanted for a dead lidar.
    """
    valid = [r for r in msg.ranges
             if math.isfinite(r) and msg.range_min <= r <= msg.range_max]
    if not valid:
        return [
            _record(robot_id, "/scan", "lidar_min_range_m", float("nan"), "m"),
            _record(robot_id, "/scan", "lidar_mean_range_m", float("nan"), "m"),
        ]
    return [
        _record(robot_id, "/scan", "lidar_min_range_m", min(valid), "m"),
        _record(robot_id, "/scan", "lidar_mean_range_m",
                sum(valid) / len(valid), "m"),
    ]


def odometry_to_records(msg, robot_id: str) -> list[dict]:
    """nav_msgs/Odometry -> linear velocity / x position."""
    return [
        _record(robot_id, "/odom", "odom_linear_velocity_m_s",
                msg.twist.twist.linear.x, "m/s"),
        _record(robot_id, "/odom", "odom_x_m",
                msg.pose.pose.position.x, "m"),
    ]


def motor_temperature_to_records(msg, robot_id: str) -> list[dict]:
    """std_msgs/Float32MultiArray [motor1_c, motor2_c] -> temperatures."""
    records = []
    if len(msg.data) > 0:
        records.append(_record(robot_id, "/motor_temperature",
                               "motor_1_temp_c", msg.data[0], "degC"))
    if len(msg.data) > 1:
        records.append(_record(robot_id, "/motor_temperature",
                               "motor_2_temp_c", msg.data[1], "degC"))
    return records


# --- Live node (requires a real ROS 2 install; untested) -----------------

def run_adapter(robot_ids: list[str], out_csv: str) -> None:  # pragma: no cover
    """Subscribe to each robot's topics and append records to ``out_csv``.

    Raises a clear RuntimeError when rclpy is unavailable instead of
    failing with a bare ImportError deep in the stack.
    """
    try:
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from sensor_msgs.msg import BatteryState, JointState, LaserScan
        from std_msgs.msg import Float32MultiArray
    except ImportError as exc:
        raise RuntimeError(
            "ROS 2 (rclpy) is not available in this environment. "
            "Run the adapter on a machine with ROS 2 installed and sourced "
            "(source /opt/ros/$ROS_DISTRO/setup.bash). The simulator + "
            "dashboard path needs no ROS 2."
        ) from exc

    import csv
    import os

    converters = [
        ("battery_state", BatteryState, battery_state_to_records),
        ("joint_states", JointState, joint_state_to_records),
        ("scan", LaserScan, laser_scan_to_records),
        ("odom", Odometry, odometry_to_records),
        ("motor_temperature", Float32MultiArray,
         motor_temperature_to_records),
    ]

    rclpy.init()
    node = Node("telemetry_platform_adapter")
    write_header = not os.path.exists(out_csv)
    handle = open(out_csv, "a", newline="")
    writer = csv.DictWriter(handle, fieldnames=[
        "timestamp", "robot_id", "topic", "metric", "value", "unit",
        "is_fault", "fault_type"])
    if write_header:
        writer.writeheader()

    def make_callback(converter, robot_id):
        def callback(msg):
            for record in converter(msg, robot_id):
                writer.writerow(record)
            handle.flush()
        return callback

    for robot_id in robot_ids:
        for topic, msg_type, converter in converters:
            node.create_subscription(
                msg_type, f"/{robot_id}/{topic}",
                make_callback(converter, robot_id), 10)

    node.get_logger().info(
        f"Collecting telemetry for {robot_ids} -> {out_csv} (Ctrl+C to stop)")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        handle.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robots", nargs="+", default=["robot_01"])
    parser.add_argument("--out", default="live_telemetry.csv")
    args = parser.parse_args()
    run_adapter(args.robots, args.out)
