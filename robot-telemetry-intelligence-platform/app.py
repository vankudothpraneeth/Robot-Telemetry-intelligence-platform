"""Robot Telemetry Intelligence Platform — Streamlit dashboard.

Identity: a dark fleet control-room.
Purpose: catch robot faults before failure.

Run:  streamlit run app.py

Sample fleet data loads instantly (no key, no GPU, no ROS 2). Upload mode
accepts any CSV in the platform schema (see README / src/schema.py).
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import dashboard_data as dd
from src.anomaly import DetectorConfig
from src.pipeline import PipelineResult, run_pipeline
from src.schema import METRIC_SPECS

SAMPLE_PATH = Path(__file__).parent / "data" / "sample_telemetry.csv"

# ------------------------------------------------------------------- theme
# Dark control-room: deep navy, cyan signal colour, severity red/amber/green.
# Base colours also live in .streamlit/config.toml so widgets match.
CSS = """
<style>
  .stApp { background: #0b1220; }
  .block-container { padding-top: 1.2rem; max-width: 1320px; }
  section[data-testid="stSidebar"] { background: #0f1a2e; border-right: 1px solid #1e3a5f; }
  section[data-testid="stSidebar"] h2 { color: #7dd3fc; font-size: 1.02rem;
    text-transform: uppercase; letter-spacing: .08em; }
  h1, h2, h3 { color: #e5eefb; letter-spacing: -0.01em; }
  .hero {
    background: linear-gradient(120deg, #081426 0%, #0c2a4a 55%, #134e4a 135%);
    border: 1px solid #1e3a5f; border-left: 6px solid #22d3ee;
    color: #e5eefb; border-radius: 16px; padding: 1.5rem 1.8rem 1.2rem;
    box-shadow: 0 12px 32px rgba(0,0,0,.45); margin-bottom: 1rem;
  }
  .hero .eyebrow { text-transform: uppercase; letter-spacing: .16em;
    font-size: .72rem; font-weight: 700; color: #22d3ee; }
  .hero h1 { color: #f0f9ff; font-size: 2.05rem; margin: .25rem 0 .35rem; }
  .hero p { color: #b6c9e2; font-size: 1rem; margin: 0; max-width: 48rem; line-height: 1.5; }
  .hero .pills { margin-top: .8rem; }
  .hero .pill { display: inline-block; background: rgba(34,211,238,.12);
    border: 1px solid rgba(34,211,238,.45); color: #a5f3fc; border-radius: 999px;
    padding: .18rem .7rem; font-size: .78rem; margin-right: .4rem; }
  .hero .pill.warn { background: rgba(245,158,11,.12); border-color: rgba(245,158,11,.5);
    color: #fcd34d; }
  .purpose-grid { display: grid; grid-template-columns: repeat(3, 1fr);
    gap: .8rem; margin: .4rem 0 1.1rem; }
  .purpose-card { background: #0f1a2e; border: 1px solid #1e3a5f;
    border-top: 4px solid #22d3ee; border-radius: 12px; padding: .9rem 1rem; }
  .purpose-card.red { border-top-color: #ef4444; }
  .purpose-card.green { border-top-color: #22c55e; }
  .purpose-card .label { text-transform: uppercase; letter-spacing: .1em;
    font-size: .68rem; font-weight: 700; color: #7dd3fc; }
  .purpose-card .body { color: #cbd5e1; font-size: .93rem; margin-top: .3rem; line-height: 1.45; }
  .robot-grid { display: grid; grid-template-columns: repeat(3, 1fr);
    gap: .8rem; margin: .5rem 0 1.1rem; }
  .robot-card { background: #0f1a2e; border: 1px solid #1e3a5f; border-radius: 14px;
    padding: .95rem 1.05rem; box-shadow: 0 4px 16px rgba(0,0,0,.35); }
  .robot-card.critical { border-color: #7f1d1d; border-left: 6px solid #ef4444; }
  .robot-card.warning  { border-color: #78350f; border-left: 6px solid #f59e0b; }
  .robot-card.healthy  { border-left: 6px solid #22c55e; }
  .robot-card .head { display: flex; align-items: center; gap: .55rem; }
  .light { width: .85rem; height: .85rem; border-radius: 50%; flex: none; }
  .light.critical { background: #ef4444; box-shadow: 0 0 12px #ef4444; }
  .light.warning  { background: #f59e0b; box-shadow: 0 0 12px #f59e0b; }
  .light.healthy  { background: #22c55e; box-shadow: 0 0 10px rgba(34,197,94,.8); }
  .robot-card .name { font-weight: 800; color: #f0f9ff; font-size: 1.05rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .robot-card .status { margin-left: auto; text-transform: uppercase; letter-spacing: .08em;
    font-size: .68rem; font-weight: 800; }
  .status.critical { color: #f87171; } .status.warning { color: #fbbf24; }
  .status.healthy { color: #4ade80; }
  .robot-card .stats { display: flex; gap: 1.2rem; margin-top: .65rem; }
  .robot-card .stat .v { color: #f0f9ff; font-weight: 800; font-size: 1.08rem; }
  .robot-card .stat .k { color: #7c93b2; text-transform: uppercase; letter-spacing: .06em;
    font-size: .64rem; font-weight: 700; }
  .robot-card .note { color: #93a9c4; font-size: .82rem; margin-top: .55rem; line-height: 1.4; }
  div[data-testid="stMetric"] { background: #0f1a2e; border: 1px solid #1e3a5f;
    border-left: 4px solid #22d3ee; border-radius: 12px; padding: .75rem .9rem; }
  div[data-testid="stMetric"] label { color: #7c93b2; text-transform: uppercase;
    letter-spacing: .04em; font-size: .62rem; font-weight: 700; }
  div[data-testid="stMetricValue"] { color: #f0f9ff; font-weight: 800; font-size: 1.45rem; }
  .stTabs [data-baseweb="tab-list"] { gap: .35rem; background: #0f1a2e;
    border: 1px solid #1e3a5f; border-radius: 12px; padding: .35rem; }
  .stTabs [data-baseweb="tab"] { border-radius: 9px; padding: .45rem .9rem;
    color: #a5c4e8; font-weight: 600; }
  .stTabs [aria-selected="true"] { background: #0e7490; color: #ecfeff; }
  .stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 600; }
  .section-note { color: #93a9c4; font-size: .9rem; margin: -.3rem 0 .7rem; }
  @media (max-width: 900px) {
    .purpose-grid, .robot-grid { grid-template-columns: 1fr; }
    .hero h1 { font-size: 1.5rem; }
  }
</style>
"""

SEVERITY_COLOURS = {"critical": "#ef4444", "warning": "#f59e0b"}
SIGNAL_COLOUR = "#22d3ee"


def style_chart(fig, height: int | None = None):
    """Give every Plotly chart the dark control-room look."""
    fig.update_layout(
        template="plotly_dark",
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#cbd5e1"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,26,46,0.55)",
        margin={"t": 48, "b": 40, "l": 50, "r": 24},
        legend={"orientation": "h"},
    )
    fig.update_xaxes(gridcolor="rgba(125,211,252,0.14)")
    fig.update_yaxes(gridcolor="rgba(125,211,252,0.14)")
    if height:
        fig.update_layout(height=height)
    return fig


st.set_page_config(page_title="Robot Telemetry — catch robot faults before failure",
                   page_icon="🤖", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Running ingestion + anomaly detection…")
def run_cached(data_fingerprint: str, raw_bytes: bytes, source: str,
               z_threshold: float, window: int) -> PipelineResult:
    raw = pd.read_csv(io.BytesIO(raw_bytes))
    config = DetectorConfig(window=window, z_threshold=z_threshold)
    return run_pipeline(raw, source=source, config=config)


def hero() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Robot Telemetry Intelligence Platform · Fleet control room</div>
          <h1>Catch robot faults before failure.</h1>
          <p>ROS 2-style telemetry from the whole fleet is validated, stored in
          DuckDB and screened by a hybrid anomaly detector — so overheating,
          battery drain, joint drift and silent sensors surface as alerts,
          not as dead robots on the floor.</p>
          <div class="pills">
            <span class="pill">▶ Sample fleet loaded — live below</span>
            <span class="pill">6 robots · 11 metrics</span>
            <span class="pill warn">Simulated data, labelled faults</span>
            <span class="pill">No API key · no GPU · no ROS 2 needed</span>
          </div>
        </div>
        <div class="purpose-grid">
          <div class="purpose-card red"><div class="label">The problem</div>
            <div class="body">Fleet faults start as small signal drifts. By the
            time a robot stops, the shift — and the data — is already lost.</div></div>
          <div class="purpose-card"><div class="label">Who it's for</div>
            <div class="body">Robotics / fleet operators and data engineers who
            need one screen for fleet health, alerts and per-robot evidence.</div></div>
          <div class="purpose-card green"><div class="label">Headline outcome</div>
            <div class="body">Every alert names the detector rule that fired, and
            detection quality is <b>measured</b> against labelled faults —
            precision / recall / F1, not claims.</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_result() -> PipelineResult | None:
    st.sidebar.header("Telemetry source")
    mode = st.sidebar.radio(
        "Where does telemetry come from?",
        ["Sample fleet data (simulated)", "Upload CSV telemetry"],
        help="Sample data is a seeded simulation of a 6-robot fleet with "
             "labelled injected faults. Upload accepts the same schema "
             "from a real exporter or the ROS 2 adapter.",
    )
    st.sidebar.caption("▶ The sample fleet is the demo: it loads instantly and "
                       "the control room below is already live.")

    st.sidebar.header("Detector tuning")
    z_threshold = st.sidebar.slider(
        "Level z-score threshold", 2.5, 8.0, 4.0, 0.5,
        help="Lower = more sensitive (more alerts, more false positives). "
             "4.0 is the evaluated default on the sample fleet.")
    window = st.sidebar.slider(
        "Baseline window (records)", 20, 120, 60, 10,
        help="How much recent history each signal is compared against. "
             "Flagged records never enter the baseline.")
    st.sidebar.caption(
        "Hybrid detector: rolling z-score + IQR fences (level metrics), "
        "rate z-score (battery), safety limits, sensor-dropout alerts. "
        "Flagged records never enter the baseline, so a sustained fault "
        "cannot become the new normal.")

    if mode.startswith("Sample"):
        raw_bytes = SAMPLE_PATH.read_bytes()
        source = "sample:sample_telemetry.csv (simulated, seed 42)"
    else:
        uploaded = st.sidebar.file_uploader(
            "Telemetry CSV", type=["csv"],
            help="Required columns: timestamp, robot_id, topic, metric, "
                 "value. Optional: unit, is_fault, fault_type.")
        if uploaded is None:
            st.info("📡 No telemetry yet. Upload a CSV in the sidebar to run the "
                    "pipeline on it, or switch back to the sample fleet data "
                    "for the instant demo.")
            st.subheader("Expected CSV schema — one row per metric observation")
            st.dataframe(pd.DataFrame([
                {"topic": s.topic, "metric": s.metric, "unit": s.unit,
                 "valid_range": f"{s.min_value} … {s.max_value}"}
                for s in METRIC_SPECS.values()
            ]), use_container_width=True, hide_index=True)
            return None
        raw_bytes = uploaded.getvalue()
        source = f"upload:{uploaded.name}"

    fingerprint = hashlib.sha256(raw_bytes).hexdigest()[:16]
    try:
        return run_cached(fingerprint, raw_bytes, source, z_threshold, window)
    except ValueError as exc:
        st.error(str(exc))
        return None


def kpi_row(result: PipelineResult) -> None:
    kpis = dd.kpi_cards(result)
    cols = st.columns(6)
    cols[0].metric("Robots", kpis["robots"], help="Distinct robots in validated telemetry.")
    cols[1].metric("Fleet health", f"{kpis['fleet_health_pct']:.0f}%",
                   help="Share of robots with no critical alert.")
    cols[2].metric("Records validated", f"{kpis['records_valid']:,}",
                   help="Telemetry rows that passed schema/range/unit checks.")
    cols[3].metric("Quarantined", f"{kpis['records_quarantined']:,}",
                   help="Rejected at ingestion with a reason — see Data quality. Never silently dropped.")
    cols[4].metric("Alerts", f"{kpis['alerts']:,}",
                   f"{kpis['critical_alerts']:,} critical",
                   help="One alert per flagged record; each names the rule that fired.")
    cols[5].metric("Max motor temp",
                   f"{kpis['max_motor_temp_c']} °C"
                   if kpis["max_motor_temp_c"] is not None else "—",
                   help="Hottest motor reading in the fleet (safety limit 78 °C).")


def robot_cards(result: PipelineResult) -> None:
    """Fleet status board: one card + status light per robot."""
    st.subheader("🛰️ Fleet status — who needs attention?")
    st.markdown("<div class='section-note'>🔴 critical alert · 🟠 warning only · "
                "🟢 healthy. Drill into any robot's signal in the Signal tab below.</div>",
                unsafe_allow_html=True)
    alerts = result.alerts
    battery = dd.latest_battery(result).set_index("robot_id")["value"].to_dict()
    cards = []
    for robot in dd.robot_options(result):
        own = alerts[alerts["robot_id"] == robot] if len(alerts) else alerts
        critical = int((own["severity"] == "critical").sum()) if len(own) else 0
        warning = int((own["severity"] == "warning").sum()) if len(own) else 0
        status = "critical" if critical else "warning" if warning else "healthy"
        label = {"critical": "● Critical", "warning": "● Warning",
                 "healthy": "● Healthy"}[status]
        batt = battery.get(robot)
        batt_text = f"{batt:.0f}%" if batt is not None and pd.notna(batt) else "—"
        if status == "healthy":
            note = "No alerts — signals within baseline and safety limits."
        else:
            top = own["fault_type"].dropna()
            top = top[~top.isin(["", "none", "None"])]
            note = (f"Mostly labelled <b>{top.mode().iloc[0]}</b> in the sample ground truth."
                    if len(top) else "Open the Alerts tab for the rules that fired.")
        cards.append(f"""
          <div class="robot-card {status}">
            <div class="head"><span class="light {status}"></span>
              <span class="name">{robot}</span>
              <span class="status {status}">{label}</span></div>
            <div class="stats">
              <div class="stat"><div class="v">{critical}</div><div class="k">Critical</div></div>
              <div class="stat"><div class="v">{warning}</div><div class="k">Warnings</div></div>
              <div class="stat"><div class="v">{batt_text}</div><div class="k">Battery (latest)</div></div>
            </div>
            <div class="note">{note}</div>
          </div>""")
    st.markdown(f"<div class='robot-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)


def evaluation_panel(result: PipelineResult) -> None:
    if result.evaluation is None:
        st.caption("No ground-truth labels in this dataset, so detector "
                   "precision/recall cannot be measured on it. Upload labelled "
                   "telemetry (is_fault / fault_type) to score the detector.")
        return
    ev = result.evaluation
    st.subheader("🎯 Detector evaluation — measured, not claimed")
    st.markdown("<div class='section-note'>Scored record-by-record against the "
                "injected fault labels in the simulated sample.</div>",
                unsafe_allow_html=True)
    cols = st.columns(4)
    cols[0].metric("Precision", f"{ev['precision']:.3f}",
                   help="Of the alerts raised, how many were real labelled faults.")
    cols[1].metric("Recall", f"{ev['recall']:.3f}",
                   help="Of the labelled fault records, how many were caught.")
    cols[2].metric("F1", f"{ev['f1']:.3f}", help="Harmonic mean of precision and recall.")
    cols[3].metric("Fault records", f"{ev['fault_records']:,}",
                   f"TP {ev['true_positives']} · FP {ev['false_positives']}"
                   f" · FN {ev['false_negatives']}")
    st.dataframe(dd.evaluation_frame(ev), use_container_width=True, hide_index=True)
    st.caption("Record-level scoring: an alert counts as correct only if "
               "that exact record was a labelled fault. Most false "
               "positives are the few records after a battery-drain fault "
               "ends, while the rate window still contains fault drain.")


def drilldown(result: PipelineResult) -> None:
    st.markdown("<div class='section-note'>One robot, one signal: the raw series, "
                "labelled fault records (×), detector alerts (●) and the safety limit.</div>",
                unsafe_allow_html=True)
    robots = dd.robot_options(result)
    metrics = dd.metric_options()
    col_robot, col_metric = st.columns(2)
    robot = col_robot.selectbox("Robot", robots,
                                index=robots.index("robot_02")
                                if "robot_02" in robots else 0,
                                help="Default: robot_02, the overheating fault.")
    metric = col_metric.selectbox(
        "Metric (topic)",
        metrics,
        index=metrics.index("motor_1_temp_c"),
        format_func=lambda m: f"{m}  ·  {METRIC_SPECS[m].topic}",
        help="ROS 2-style topic shown after each metric.",
    )
    series, alerts = dd.drilldown_series(result, robot, metric)
    spec = METRIC_SPECS[metric]
    if not len(series):
        st.info(f"No validated records for {robot} · {metric} in this dataset.")
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series["timestamp"], y=series["value"], mode="lines",
        name=f"{metric} ({spec.unit})",
        line={"width": 1.8, "color": SIGNAL_COLOUR}))
    fault_rows = series[series["is_fault"].astype(bool)]
    if len(fault_rows):
        fig.add_trace(go.Scatter(
            x=fault_rows["timestamp"], y=fault_rows["value"], mode="markers",
            name="labelled fault", marker={"size": 8, "symbol": "x",
                                           "color": "#f59e0b"}))
    if len(alerts):
        fig.add_trace(go.Scatter(
            x=alerts["timestamp"], y=alerts["value"], mode="markers",
            name="alert", marker={"size": 6, "color": "#ef4444",
                                  "opacity": 0.7}))
    if spec.safety_high is not None:
        fig.add_hline(y=spec.safety_high, line_dash="dash", line_color="#ef4444",
                      annotation_text=f"safety limit {spec.safety_high}")
    if spec.safety_low is not None:
        fig.add_hline(y=spec.safety_low, line_dash="dash", line_color="#ef4444",
                      annotation_text=f"safety limit {spec.safety_low}")
    fig.update_layout(
        title=f"{robot} · {spec.topic} · {metric}",
        xaxis_title="time (UTC)", yaxis_title=f"{metric} [{spec.unit}]")
    st.plotly_chart(style_chart(fig, height=430), use_container_width=True, key="drilldown_chart")
    st.caption(f"{len(series):,} validated records · {len(alerts):,} alerts "
               f"on this series. Missing stretches are sensor dropouts "
               f"(quarantined at ingestion, alerted as dropout).")


def fleet_charts(result: PipelineResult) -> None:
    col_alerts, col_battery = st.columns(2)
    with col_alerts:
        st.markdown("**🚨 Alerts by robot** — critical (red) vs warning (amber)")
        by_robot = dd.alerts_by_robot(result)
        if len(by_robot):
            fig = px.bar(by_robot, x="robot_id", y="alerts",
                         color="severity", barmode="stack",
                         color_discrete_map=SEVERITY_COLOURS)
            st.plotly_chart(style_chart(fig, height=320), use_container_width=True, key="alerts_by_robot_chart")
        else:
            st.success("No alerts — every robot is within baseline and safety limits.")
    with col_battery:
        st.markdown("**🔋 Latest battery by robot**")
        battery = dd.latest_battery(result)
        if len(battery):
            fig = px.bar(battery, x="robot_id", y="value",
                         labels={"value": "battery %"},
                         color_discrete_sequence=["#22c55e"])
            fig.update_yaxes(range=[0, 100])
            st.plotly_chart(style_chart(fig, height=320), use_container_width=True, key="battery_chart")
        else:
            st.info("No battery telemetry in this dataset.")


def alerts_table(result: PipelineResult) -> None:
    st.markdown("<div class='section-note'>Every alert names the detector rule(s) "
                "that fired (<code>methods</code>). Filter by severity or robot, "
                "then export for the incident record.</div>", unsafe_allow_html=True)
    col_sev, col_robot = st.columns(2)
    severity = col_sev.selectbox("Severity", ["all", "critical", "warning"],
                                 help="Critical = safety limit / strong anomaly; "
                                      "warning = weaker statistical signal.")
    robots = ["all"] + dd.robot_options(result)
    robot = col_robot.selectbox("Robot filter", robots)
    table = result.store.alerts_table(
        severity=None if severity == "all" else severity,
        robot_id=None if robot == "all" else robot)
    st.caption(f"{len(table):,} alerts. `fault_type` is the ground-truth "
               f"label where the dataset provides one.")
    if len(table):
        st.dataframe(table, use_container_width=True, hide_index=True, height=360)
    else:
        st.success("No alerts match this filter.")
    st.download_button("⬇️ Download alerts CSV",
                       table.to_csv(index=False).encode(),
                       file_name="alerts.csv", mime="text/csv")


def data_quality(result: PipelineResult) -> None:
    summary = result.ingestion.summary()
    st.markdown("<div class='section-note'>Bad records are quarantined with a "
                "machine-readable reason — never silently dropped. Missing-value "
                "clusters are sensor dropouts and also raise alerts.</div>",
                unsafe_allow_html=True)
    st.write(f"**Source:** `{summary['source']}` · "
             f"**Ingested at:** {summary['ingested_at']} · "
             f"**Rows in:** {summary['rows_in']:,} · "
             f"**Valid:** {summary['rows_valid']:,} · "
             f"**Quarantined:** {summary['rows_quarantined']:,}")
    reasons = dd.quarantine_reasons(result)
    if len(reasons):
        fig = px.bar(reasons, x="quarantine_reason", y="records",
                     color_discrete_sequence=["#f59e0b"])
        st.plotly_chart(style_chart(fig, height=280), use_container_width=True, key="quarantine_chart")
        st.dataframe(result.ingestion.quarantine.head(100),
                     use_container_width=True, hide_index=True)
    else:
        st.success("Nothing quarantined — every record passed validation.")


def main() -> None:
    hero()
    result = load_result()
    if result is None:
        return
    kpi_row(result)
    robot_cards(result)
    evaluation_panel(result)
    tabs = st.tabs(["📈 1 · Signal drill-down", "🚨 2 · Alerts",
                    "🛰️ 3 · Fleet charts", "🧪 4 · Data quality"])
    with tabs[0]:
        drilldown(result)
    with tabs[1]:
        alerts_table(result)
    with tabs[2]:
        fleet_charts(result)
    with tabs[3]:
        data_quality(result)
    with st.expander("How it works & honest limits"):
        st.markdown(
            "- **Topics simulated:** `/battery_state`, "
            "`/motor_temperature`, `/joint_states`, `/scan` (lidar "
            "summary), `/odom` — 11 metrics, 6 robots, 30 s cadence, 3 h.\n"
            "- **Faults injected with labels:** overheating, battery-drain "
            "anomaly, joint drift, sensor dropout (2 robots stay healthy "
            "as controls), plus a few corrupt records for quarantine.\n"
            "- **Detection:** rolling z-score + IQR fences, battery rate "
            "z-score, safety limits, dropout alerts; flagged records are "
            "excluded from the baseline so sustained faults keep alerting.\n"
            "- **Limits:** data is simulated, not from a real robot; the "
            "`rclpy` adapter in `src/ros2_adapter.py` is documented but "
            "**untested** (no ROS 2 in the build environment); thresholds "
            "are tuned on this simulation and would need re-tuning on "
            "real fleet data.")


if __name__ == "__main__":
    main()
