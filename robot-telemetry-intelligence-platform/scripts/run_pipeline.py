#!/usr/bin/env python3
"""Run the ingestion -> detection -> evaluation pipeline from the CLI.

Examples:
    python scripts/run_pipeline.py                      # shipped sample data
    python scripts/run_pipeline.py --input live.csv     # your own telemetry
    python scripts/run_pipeline.py --db fleet.duckdb    # persist to DuckDB
    python scripts/run_pipeline.py --alerts-out alerts.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.anomaly import DetectorConfig  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402

DEFAULT_INPUT = (Path(__file__).resolve().parents[1]
                 / "data" / "sample_telemetry.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(DEFAULT_INPUT),
                        help="Telemetry CSV in the platform schema")
    parser.add_argument("--db", default=":memory:",
                        help="DuckDB path (default: in-memory)")
    parser.add_argument("--alerts-out", default=None,
                        help="Optional path to write the alerts CSV")
    parser.add_argument("--z-threshold", type=float, default=4.0)
    parser.add_argument("--window", type=int, default=60)
    args = parser.parse_args()

    raw = pd.read_csv(args.input)
    config = DetectorConfig(window=args.window, z_threshold=args.z_threshold)
    result = run_pipeline(raw, source=f"csv:{Path(args.input).name}",
                          config=config, db_path=args.db)
    print(json.dumps(result.summary(), indent=2, default=str))

    if args.alerts_out:
        result.alerts.to_csv(args.alerts_out, index=False)
        print(f"Wrote {len(result.alerts):,} alerts to {args.alerts_out}")
    result.store.close()


if __name__ == "__main__":
    main()
