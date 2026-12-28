# 🤖 Robot Telemetry Intelligence Platform

<!-- ⚠️ Replace USERNAME below with your GitHub username after pushing, so the CI badge works. -->
[![CI](https://github.com/USERNAME/robot-telemetry-intelligence-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/USERNAME/robot-telemetry-intelligence-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B)
![Licence: MIT](https://img.shields.io/badge/Licence-MIT-green)

## Catch robot faults before failure.

> **The problem:** fleet faults start as small signal drifts; by the time a
> robot stops, the shift — and the data — is already lost.
> **Who it's for:** robotics / fleet operators and data engineers who need
> one screen for fleet health, alerts and per-robot evidence.
> **Headline outcome:** every alert names the detector rule that fired, and
> detection quality is *measured* against labelled faults (precision / recall
> / F1 below), not claimed.
>
> **▶ Primary demo action:** run the app — the simulated sample fleet loads
> instantly into the dark **control-room** dashboard (fleet status lights,
> per-robot cards, severity colours, signal drill-down). No upload needed.

**What it is:** a data platform for robot fleets. ROS 2-style telemetry
topics are ingested, validated, stored in DuckDB and run through a hybrid
anomaly detector; a Streamlit dashboard shows fleet health, alerts and
per-robot/topic drill-downs. Because the sample fleet is a **seeded
simulation with labelled injected faults**, detection quality is
*measured* (precision / recall / F1 against ground truth), not claimed.

**Why I built it:** it sits at the intersection of robot software, data
platforms and AI-for-data — topic/schema design, ingestion with
quarantine and provenance, SQL storage, statistically evaluated anomaly
detection, and an operator dashboard — in one runnable system. Sample
data loads instantly: no API key, no GPU, no ROS 2 install needed.

![Control room — purpose hero, fleet KPIs, robot status cards, measured detector evaluation](screenshots/dashboard.png)

![Signal drill-down — overheating fault, labelled vs alerted, safety limit](screenshots/drilldown.png)

![Alerts — severity filters; every alert names the detector rule that fired](screenshots/alerts.png)

## Measured results (shipped sample data, seed 42)

| | |
|---|---|
| Dataset | 23,774 records in → 23,700 validated, 74 quarantined |
| Fleet | 6 robots × 11 metrics × 360 steps (30 s cadence, 3 hours) |
| Labelled fault records | 510 (4 fault types, 2 healthy control robots) |
| Alerts raised | 520 (494 critical, 26 warning) |
| **Precision / Recall / F1** | **0.958 / 0.977 / 0.967** (TP 498 · FP 22 · FN 12) |

Per-fault-type recall: battery-drain anomaly **0.992** (238/240) ·
joint drift **0.978** (88/90) · overheating **0.933** (112/120) ·
sensor dropout **1.000** (60/60). Across 6 different simulation seeds
F1 stays in **0.961–0.974**, so the thresholds are not overfit to one
seed (the test suite checks this). Scoring is record-level: an alert is
correct only if that exact record was a labelled fault. Most false
positives are the few records after a battery-drain fault ends, while
the rate window still contains fault drain. Reproduce with
`python scripts/run_pipeline.py`.

## Quick start

```bash
git clone https://github.com/USERNAME/robot-telemetry-intelligence-platform.git
cd robot-telemetry-intelligence-platform
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py        # sample fleet loads instantly
```

Or run the pipeline headlessly (prints ingestion, KPIs and measured
metrics as JSON):

```bash
python scripts/run_pipeline.py                          # shipped sample
python scripts/run_pipeline.py --input your_telemetry.csv --alerts-out alerts.csv
python scripts/generate_sample_data.py                  # regenerate sample (seeded)
pip install -r requirements-dev.txt                     # core + pytest
pytest -q                                               # 49 tests
```

Docker (see [honest limits](#honest-limits) — not build-tested in the
authoring environment):

```bash
docker compose up --build   # http://localhost:8501
```

## What goes in, what comes out

**Input** — tidy/long telemetry, one row per metric observation (the
shape rosbag2/MCAP exporters produce when topics are flattened):

| column | meaning |
|---|---|
| `timestamp` | ISO-8601 observation time (UTC) |
| `robot_id` | e.g. `robot_01` |
| `topic` | ROS 2-style topic, e.g. `/battery_state` |
| `metric` | e.g. `battery_percent` |
| `value` | numeric observation |
| `unit` | optional; must match the schema if present |
| `is_fault`, `fault_type` | optional ground-truth labels (evaluation only) |

Topics/metrics: `/battery_state` (percent, voltage),
`/motor_temperature` (motor 1/2 °C), `/joint_states` (joint 1/2
position rad, joint 1 velocity), `/scan` (lidar min/mean range),
`/odom` (linear velocity, x position). Upload mode in the dashboard
accepts any CSV in this schema.

**Outputs** — fleet-health KPIs, an alerts table (timestamp, robot,
topic, metric, value, **which detector rule fired**, score, severity;
downloadable as CSV), per-robot/topic time-series drill-downs with
alert/fault markers, quarantine breakdown with reasons, and — when
labels are present — measured precision/recall/F1.

## Architecture

```mermaid
flowchart LR
    SIM["Seeded fleet simulator<br/>src/simulator.py"] --> ING
    UP["Uploaded CSV"] --> ING
    ROS["ROS 2 adapter (optional,<br/>untested) src/ros2_adapter.py"] -.-> ING
    ING["Ingestion + validation<br/>schema/range/unit checks,<br/>dedupe, provenance<br/>src/ingestion.py"]
    ING -->|valid| DB[("DuckDB<br/>telemetry · quarantine<br/>alerts · ingestion_runs<br/>src/storage.py")]
    ING -->|rejected + reason| DB
    DB --> DET["Hybrid anomaly detection<br/>rolling z-score + IQR,<br/>battery rate z-score,<br/>safety limits, dropout<br/>src/anomaly.py"]
    DET --> DB
    DB --> DASH["Streamlit dashboard<br/>KPIs · alerts · drill-down<br/>app.py"]
    DET --> EVAL["Evaluation vs labels<br/>precision / recall / F1"]
```

## How detection works

Five transparent rules; every alert names the rule(s) that fired:

1. **Rolling z-score** (level metrics) vs a trailing baseline window.
2. **Rolling IQR fences** on the same baseline (robust to skew).
3. **Rate z-score** for battery metrics — a drain fault is a *rate*
   anomaly, and lost charge never returns, so level alerting would fire
   forever after the incident.
4. **Safety limits** — absolute thresholds (motor > 78 °C, battery
   < 25 %, lidar min range < 0.25 m, …).
5. **Sensor dropout** — missing values quarantined at ingestion become
   dropout alerts; a silent sensor is itself a fault.

Two design decisions worth noting:

- **Baseline-contamination guard:** flagged records never enter the
  baseline. Without this, a motor sitting at 85 °C becomes "normal"
  within one window and the detector goes quiet mid-incident (my first
  version scored F1 ≈ 0.40 for exactly this reason).
- **Gap / step-back resets:** after a reporting gap, or an abrupt step
  back toward baseline (recalibrated joint, cooled motor), the baseline
  re-warms instead of alerting forever on the recovered signal.

Ingestion never silently drops data: bad records land in a quarantine
table with a machine-readable reason (`out_of_range`, `missing_value`,
`duplicate_key`, `unknown_metric`, `unit_mismatch`, `missing_robot_id`,
`bad_timestamp`, `topic_mismatch`), and every accepted row carries
provenance (`source`, `ingested_at`).

## Injected faults (sample data)

| fault | robot | signal |
|---|---|---|
| `sensor_dropout` | robot_01 | lidar values missing for 15 min |
| `overheating` | robot_02 | both motor temps ramp +26…30 °C, held 30 min |
| `battery_drain_anomaly` | robot_03 | drain ~8× normal for 60 min (charge loss persists) |
| `joint_drift` | robot_04 | joint_1 offset ramps to +0.55 rad, held 45 min |
| — (healthy controls) | robot_05, robot_06 | no faults |

Plus 14 deliberately corrupt records (sentinel values, unknown metric,
duplicates, …) so the quarantine path is exercised by the sample.

## ROS 2 adapter (optional)

`src/ros2_adapter.py` maps live topics (`sensor_msgs/BatteryState`,
`JointState`, `LaserScan`, `nav_msgs/Odometry`, motor temperatures)
into the platform schema. `rclpy` is imported lazily, so the dashboard
never needs ROS 2. On a ROS 2 machine:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
python -m src.ros2_adapter --robots robot_01 robot_02 --out live.csv
python scripts/run_pipeline.py --input live.csv
```

## Honest limits

- **The data is simulated.** Signals are plausible (slow load cycles,
  quasi-static joints, correlated battery voltage) but no real robot
  produced them; thresholds are tuned on this simulation and would need
  re-tuning and re-evaluation on real fleet data.
- **The ROS 2 adapter is untested.** There was no ROS 2 in the build
  environment. Its pure message-conversion functions are unit-tested
  with fake messages; the live `rclpy` node has never run. Treat it as
  a documented starting point for hardware validation.
- **Docker is untested** for the same reason (no Docker available);
  the Dockerfile follows the standard Streamlit-on-slim pattern.
- Faults end abruptly in the simulation (recalibration / cooling step)
  rather than decaying gradually.
- Detection assumes roughly regular sampling and needs a short
  baseline warm-up (20 records) before statistical rules arm; safety
  limits and dropout alerts work from the first record.
- One alert per flagged record — incident grouping/deduplication and
  alert routing (Slack/PagerDuty) are future work, as are learned
  models (e.g. an autoencoder or forecasting residual) benchmarked
  against this statistical baseline.

## Project layout

```
app.py                        Streamlit dashboard (thin view)
src/schema.py                 topics, metrics, units, ranges, safety limits
src/simulator.py              seeded fleet + labelled fault injection
src/ingestion.py              validation, quarantine, provenance
src/storage.py                DuckDB tables + queries
src/anomaly.py                hybrid detector + evaluation
src/pipeline.py               ingest → store → detect → evaluate
src/dashboard_data.py         chart/KPI prep (pure, unit-tested)
src/ros2_adapter.py           optional rclpy adapter (untested, see limits)
scripts/run_pipeline.py       CLI pipeline + measured metrics
scripts/generate_sample_data.py
data/sample_telemetry.csv     shipped sample (23,774 records, seed 42)
tests/                        49 tests
```

## Deploy to Streamlit Community Cloud (free)

1. Push this repo to GitHub (below).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, **New app** → pick this repository, branch `main`, main file
   `app.py`.
3. Deploy. Core `requirements.txt` is deliberately light (no ROS 2, no
   GPU), so the free tier installs it as-is. No secrets are needed.

## Publish to GitHub

```bash
# 1. Create an empty repo named robot-telemetry-intelligence-platform
#    on github.com (no README/licence — this repo already has them).
# 2. Then, from this folder:
git remote add origin https://github.com/USERNAME/robot-telemetry-intelligence-platform.git
git push -u origin main
# 3. Replace USERNAME in the badge/clone URLs at the top of this README.
```

Suggested repository topics: `ros2`, `robotics`, `telemetry`,
`anomaly-detection`, `duckdb`, `streamlit`, `data-platform`,
`fleet-monitoring`, `python`.

## Licence

[MIT](LICENSE) © 2026 Praneeth.
