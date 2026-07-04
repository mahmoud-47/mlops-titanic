import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from train import (  # noqa: E402
    CATEGORICAL_FEATURES,
    DATA_PATH,
    NUMERIC_FEATURES,
    TARGET,
    build_pipeline,
)


@pytest.fixture(scope="session")
def trained_pipeline():
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    pipeline = build_pipeline()
    pipeline.fit(X, y)
    return pipeline


@pytest.fixture()
def model_dir(tmp_path, trained_pipeline):
    joblib.dump(trained_pipeline, tmp_path / "model.pkl")
    metadata = {
        "model_name": "titanic-survival",
        "version": "test",
        "run_id": "test-run",
        "alias": "champion",
        "git_commit": "test-sha",
        "accuracy": 1.0,
        "f1_score": 1.0,
        "exported_at": "test",
    }
    with open(tmp_path / "metadata.json", "w") as f:
        json.dump(metadata, f)
    return tmp_path


@pytest.fixture()
def client(model_dir, monkeypatch):
    from app import model_loader

    monkeypatch.setattr(model_loader, "MODEL_PATH", model_dir / "model.pkl")
    monkeypatch.setattr(model_loader, "METADATA_PATH", model_dir / "metadata.json")
    monkeypatch.setattr(model_loader, "_model", None)
    monkeypatch.setattr(model_loader, "_metadata", None)

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
