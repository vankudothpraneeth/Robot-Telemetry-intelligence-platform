import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import run_pipeline  # noqa: E402
from src.simulator import generate_fleet_telemetry  # noqa: E402


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    return generate_fleet_telemetry(seed=42)


@pytest.fixture(scope="session")
def pipeline_result(sample_df):
    result = run_pipeline(sample_df, source="test:sample")
    yield result
    result.store.close()
