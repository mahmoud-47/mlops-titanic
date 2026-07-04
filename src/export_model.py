"""Promote the current champion model out of MLflow into a self-contained artifact.

This is the bridge between "a versioned pointer in a registry" and "a plain
file baked into a Docker image". It runs once, at build time (locally or in
CI), never inside the served container. The served app never imports mlflow
and never talks to the tracking server.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

MODEL_NAME = "titanic-survival"
REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def main():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    try:
        version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        raise RuntimeError(f"{MODEL_NAME} has no version aliased as champion yet")
    run = client.get_run(version.run_id)

    model_uri = f"models:/{MODEL_NAME}@champion"
    model = mlflow.sklearn.load_model(model_uri)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "model.pkl")

    metadata = {
        "model_name": MODEL_NAME,
        "version": version.version,
        "run_id": version.run_id,
        "alias": "champion",
        "git_commit": run.data.tags.get("git_commit", "unknown"),
        "accuracy": run.data.metrics.get("accuracy"),
        "f1_score": run.data.metrics.get("f1_score"),
        "exported_at": datetime.utcnow().isoformat() + "Z",
    }
    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"exported {MODEL_NAME} version {version.version} to {MODELS_DIR}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
