"""Anomaly detection over validated telemetry, plus labelled evaluation.

The detector is a transparent hybrid — no black box, every alert says
which rule fired:

1. **Rolling z-score** (level metrics) — each value is compared with a
   trailing baseline window of the same robot+metric.
   ``|z| >= z_threshold`` alerts.
2. **Rolling IQR fences** (level metrics) — value outside
   ``[Q1 - k*IQR, Q3 + k*IQR]`` of the baseline alerts. Robust when the
   baseline distribution is skewed.
3. **Rate z-score** (battery metrics) — the rate of change over the last
   ``rate_window`` records is z-scored against baseline rates, because a
   drain fault is a *rate* anomaly long before the level looks unusual,
   and lost charge never returns (level alerting would fire forever).
4. **Safety limits** — absolute hard thresholds from the schema
   (e.g. motor temperature > 78 degC), the rule a real fleet would page
   on regardless of statistics.
5. **Sensor dropout** — quarantined ``missing_value`` records become
   dropout alerts: the sensor stopped reporting, which is itself a fault.

**Baseline-contamination guard:** flagged records are *not* admitted into
the trailing baseline. Without this, a sustained fault (a motor sitting
at 85 degC for an hour) becomes the new normal within one window and the
detector goes quiet mid-incident — the classic failure of naive rolling
detectors. The trade-off is that a legitimate permanent step change
(e.g. a heavier payload raising the temperature baseline) keeps alerting
until an operator resets the baseline; that is the safer failure mode
for a fleet, and it is stated in the README limits.

Alerts are one row per flagged record with the methods that fired, a
score (max |z| where available) and a severity. When ground-truth labels
(``is_fault``) are present, :func:`evaluate_alerts` reports measured
precision / recall / F1 overall and recall per fault type.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ingestion import REASON_MISSING_VALUE
from .schema import METRIC_SPECS

ALERT_COLUMNS = [
    "timestamp", "robot_id", "topic", "metric", "value",
    "methods", "score", "severity", "is_fault", "fault_type",
]


@dataclass(frozen=True)
class DetectorConfig:
    window: int = 60            # trailing baseline size (accepted records)
    min_periods: int = 20       # baseline points required before scoring
    z_threshold: float = 4.0    # level z-score alert threshold
    iqr_factor: float = 4.0     # IQR fence width multiplier
    rate_window: int = 8        # records over which the rate is measured
    rate_z_threshold: float = 3.5


def _detect_group(
    values: np.ndarray,
    timestamps_ns: np.ndarray,
    metric: str,
    config: DetectorConfig,
) -> list[tuple[list[str], float]]:
    """Sequential detection for one robot+metric series.

    Returns, per record, (methods_fired, score). Records are processed in
    time order; only unflagged records join the baseline (see module
    docstring). Assumes roughly regular sampling for the rate feature.

    Two reset rules keep the frozen baseline from locking in forever:

    - **Gap reset** — after a long reporting gap (sensor dropout), the
      pre-gap baseline is stale, so it is discarded and re-warmed;
      safety limits still apply during re-warm.
    - **Step-back reset** — an abrupt step *toward* the baseline after a
      flagged run (e.g. a recalibrated joint, a cooled motor) marks the
      incident as cleared and re-warms the baseline instead of alerting
      on the recovered signal's new phase.
    """
    spec = METRIC_SPECS.get(metric)
    mode = spec.detect_mode if spec else "none"
    baseline: list[float] = []        # accepted level values
    rate_baseline: list[float] = []   # accepted rates
    results: list[tuple[list[str], float]] = []

    diffs = np.diff(timestamps_ns)
    typical_gap = np.median(diffs) if len(diffs) else 0
    prev_value: float | None = None
    prev_flagged = False

    for i, value in enumerate(values):
        methods: list[str] = []
        score = np.nan

        if i > 0 and typical_gap > 0 and \
                timestamps_ns[i] - timestamps_ns[i - 1] > 4 * typical_gap:
            baseline.clear()
            rate_baseline.clear()
            prev_flagged = False

        if mode == "level" and prev_flagged and prev_value is not None \
                and len(baseline) >= config.min_periods:
            window = np.asarray(baseline[-config.window:])
            mean, std = window.mean(), window.std(ddof=1)
            if std > 0 and abs(value - prev_value) > 8 * std \
                    and abs(value - mean) < abs(prev_value - mean):
                baseline.clear()
                rate_baseline.clear()

        if mode == "level" and len(baseline) >= config.min_periods:
            window = np.asarray(baseline[-config.window:])
            mean, std = window.mean(), window.std(ddof=1)
            if std > 0:
                z = (value - mean) / std
                score = abs(z)
                if abs(z) >= config.z_threshold:
                    methods.append("rolling_zscore")
            q1, q3 = np.quantile(window, [0.25, 0.75])
            iqr = q3 - q1
            if value < q1 - config.iqr_factor * iqr or \
                    value > q3 + config.iqr_factor * iqr:
                methods.append("rolling_iqr")

        rate = None
        if mode == "rate" and i >= config.rate_window:
            rate = (value - values[i - config.rate_window]) / config.rate_window
            if len(rate_baseline) >= config.min_periods:
                window = np.asarray(rate_baseline[-config.window:])
                mean, std = window.mean(), window.std(ddof=1)
                if std > 0:
                    z = (rate - mean) / std
                    score = abs(z)
                    if abs(z) >= config.rate_z_threshold:
                        methods.append("rate_zscore")

        if spec is not None:
            if spec.safety_high is not None and value > spec.safety_high:
                methods.append("safety_limit")
            elif spec.safety_low is not None and value < spec.safety_low:
                methods.append("safety_limit")

        results.append((methods, score))
        if not methods:
            baseline.append(float(value))
            if rate is not None:
                rate_baseline.append(float(rate))
        prev_value = float(value)
        prev_flagged = bool(methods)

    return results


def detect_anomalies(
    valid: pd.DataFrame,
    quarantine: pd.DataFrame | None = None,
    config: DetectorConfig = DetectorConfig(),
) -> pd.DataFrame:
    """Run the hybrid detector; returns one alert row per flagged record."""
    alerts: list[pd.DataFrame] = []

    if len(valid):
        df = valid.sort_values(["robot_id", "metric", "timestamp"],
                               kind="mergesort").reset_index(drop=True)
        methods_col: list[str] = [""] * len(df)
        score_col = np.full(len(df), np.nan)
        for (_, metric), idx in df.groupby(["robot_id", "metric"],
                                           sort=False).groups.items():
            idx = np.asarray(sorted(idx))
            values = df.loc[idx, "value"].to_numpy(dtype=float)
            timestamps_ns = df.loc[idx, "timestamp"].astype(
                "int64").to_numpy()
            for position, (methods, score) in enumerate(
                    _detect_group(values, timestamps_ns, metric, config)):
                if methods:
                    methods_col[idx[position]] = "+".join(methods)
                    score_col[idx[position]] = score

        flagged = np.array([bool(m) for m in methods_col])
        if flagged.any():
            out = df.loc[flagged, ["timestamp", "robot_id", "topic",
                                   "metric", "value", "is_fault",
                                   "fault_type"]].copy()
            out["methods"] = [m for m in methods_col if m]
            out["score"] = np.round(score_col[flagged], 2)
            out["severity"] = np.where(
                out["methods"].str.contains("safety_limit")
                | (out["score"] >= 8),
                "critical", "warning")
            alerts.append(out[ALERT_COLUMNS])

    # Sensor dropout: missing values quarantined at ingestion are alerts.
    if quarantine is not None and len(quarantine):
        dropout = quarantine[quarantine["quarantine_reason"]
                             == REASON_MISSING_VALUE]
        if len(dropout):
            out = dropout[["timestamp", "robot_id", "topic", "metric",
                           "value", "is_fault", "fault_type"]].copy()
            out["methods"] = "sensor_dropout"
            out["score"] = np.nan
            out["severity"] = "critical"
            alerts.append(out[ALERT_COLUMNS])

    if not alerts:
        return pd.DataFrame(columns=ALERT_COLUMNS)
    result = pd.concat(alerts, ignore_index=True)
    result = result.sort_values(["timestamp", "robot_id", "metric"],
                                kind="mergesort").reset_index(drop=True)
    return result


def evaluate_alerts(alerts: pd.DataFrame, labelled: pd.DataFrame) -> dict:
    """Measured precision/recall/F1 of alerts vs ``is_fault`` ground truth.

    ``labelled`` is every ingested record that carries a label (valid +
    quarantined). An alert is a true positive when its
    ``(timestamp, robot_id, metric)`` key is a labelled fault record.
    """
    fault = labelled[labelled["is_fault"].astype(bool)]
    fault_keys = set(zip(fault["timestamp"], fault["robot_id"], fault["metric"]))
    alert_keys = set(zip(alerts["timestamp"], alerts["robot_id"],
                         alerts["metric"])) if len(alerts) else set()

    tp = len(alert_keys & fault_keys)
    fp = len(alert_keys - fault_keys)
    fn = len(fault_keys - alert_keys)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)

    per_fault: dict[str, dict] = {}
    for fault_type, group in fault.groupby("fault_type"):
        keys = set(zip(group["timestamp"], group["robot_id"], group["metric"]))
        caught = len(keys & alert_keys)
        per_fault[str(fault_type)] = {
            "fault_records": len(keys),
            "detected": caught,
            "recall": round(caught / len(keys), 4) if keys else 0.0,
        }

    return {
        "fault_records": len(fault_keys),
        "alerts": len(alert_keys),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_fault_type": per_fault,
    }
