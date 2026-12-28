from src import dashboard_data as dd


def test_robot_and_metric_options(pipeline_result):
    assert dd.robot_options(pipeline_result) == [
        f"robot_0{i}" for i in range(1, 7)]
    assert "motor_1_temp_c" in dd.metric_options()
    assert len(dd.metric_options()) == 11


def test_kpi_cards(pipeline_result):
    cards = dd.kpi_cards(pipeline_result)
    assert cards["robots"] == 6
    assert cards["max_motor_temp_c"] > 78
    assert 0 < cards["mean_latest_battery_pct"] < 100


def test_drilldown_series_and_alerts(pipeline_result):
    series, alerts = dd.drilldown_series(pipeline_result, "robot_04",
                                         "joint_1_position_rad")
    assert len(series) == 360
    assert len(alerts) >= 85  # joint drift window
    assert series["is_fault"].sum() == 90


def test_alerts_by_robot_and_quarantine_reasons(pipeline_result):
    by_robot = dd.alerts_by_robot(pipeline_result)
    assert by_robot["alerts"].sum() == len(pipeline_result.alerts)
    reasons = dd.quarantine_reasons(pipeline_result)
    assert reasons["records"].sum() == 74
    assert reasons.iloc[0]["quarantine_reason"] == "missing_value"


def test_evaluation_frame(pipeline_result):
    frame = dd.evaluation_frame(pipeline_result.evaluation)
    assert len(frame) == 4
    assert frame["fault_records"].sum() == 510
