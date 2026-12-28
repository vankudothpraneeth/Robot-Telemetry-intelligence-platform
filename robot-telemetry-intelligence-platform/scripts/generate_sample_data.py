#!/usr/bin/env python3
"""Regenerate data/sample_telemetry.csv from the seeded simulator.

Usage:  python scripts/generate_sample_data.py [--seed 42]
The shipped CSV was produced by exactly this command with the default seed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulator import DEFAULT_SEED, generate_fleet_telemetry  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1]
                    / "data" / "sample_telemetry.csv"),
    )
    args = parser.parse_args()

    df = generate_fleet_telemetry(seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} records "
          f"({int(df['is_fault'].sum()):,} labelled fault records) to {out}")


if __name__ == "__main__":
    main()
