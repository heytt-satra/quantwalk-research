import json

import pandas as pd
import pytest

from quantwalk.cli import digest, verify
from quantwalk.data import fixture, validate


def test_reject_open_session():
    data = fixture(2)
    today = pd.Timestamp.now("UTC").normalize()
    data["date"] = pd.date_range(end=today, periods=2).strftime("%Y-%m-%d")
    with pytest.raises(ValueError, match="has not closed"):
        validate(data)


def test_artifact_integrity_and_source_identity(tmp_path):
    expected = [
        "predictions.csv",
        "folds.json",
        "ledger.csv",
        "forecast_scores.csv",
        "portfolio_scores.csv",
    ]
    for name in expected:
        (tmp_path / name).write_bytes(name.encode())
    source = tmp_path / "source.csv"
    source.write_bytes(b"source")
    manifest = {
        "schema": 1,
        "input_sha256": digest(b"source"),
        "artifacts": {name: digest(name.encode()) for name in expected},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    verify(tmp_path, source)
    source.write_bytes(b"different")
    with pytest.raises(ValueError, match="input checksum"):
        verify(tmp_path, source)
    (tmp_path / "ledger.csv").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="ledger.csv"):
        verify(tmp_path, None)
