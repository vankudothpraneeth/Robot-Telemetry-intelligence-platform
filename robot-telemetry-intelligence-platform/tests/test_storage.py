from src.storage import TelemetryStore


def test_fleet_kpis(pipeline_result):
    kpis = pipeline_result.store.fleet_kpis()
    assert kpis["robots"] == 6
    assert kpis["records_valid"] == 23_700
    assert kpis["records_quarantined"] == 74
    assert kpis["alerts"] == len(pipeline_result.alerts)
    assert kpis["robots_critical"] == 4
    assert kpis["fleet_health_pct"] == 33.3


def test_latest_metric_by_robot(pipeline_result):
    latest = pipeline_result.store.latest_metric_by_robot("battery_percent")
    assert len(latest) == 6
    # robot_03 suffered the drain fault: lowest final charge.
    assert latest.loc[latest["value"].idxmin(), "robot_id"] == "robot_03"


def test_metric_series_drilldown(pipeline_result):
    series = pipeline_result.store.metric_series("robot_02",
                                                 "motor_1_temp_c")
    assert len(series) == 360
    assert series["timestamp"].is_monotonic_increasing
    assert series["value"].max() > 78  # overheating crossed safety limit


def test_alerts_table_filters(pipeline_result):
    store = pipeline_result.store
    critical = store.alerts_table(severity="critical")
    assert (critical["severity"] == "critical").all()
    robot = store.alerts_table(robot_id="robot_01")
    assert (robot["robot_id"] == "robot_01").all()
    assert len(robot) >= 60  # dropout alerts


def test_ingestion_run_provenance_recorded(pipeline_result):
    runs = pipeline_result.store.query("SELECT * FROM ingestion_runs")
    assert len(runs) == 1
    assert runs.iloc[0]["source"] == "test:sample"
    assert runs.iloc[0]["rows_in"] == 23_774


def test_empty_store_queries():
    with TelemetryStore() as store:
        kpis = store.fleet_kpis()
        assert kpis["robots"] == 0
        assert kpis["fleet_health_pct"] == 0.0
        assert len(store.alerts_table()) == 0
