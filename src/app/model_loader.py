import json
from pathlib import Path

import joblib

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = REPO_ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
METADATA_PATH = MODELS_DIR / "metadata.json"

_model = None
_metadata = None


def load():
    global _model, _metadata
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Run export_model.py before starting the app."
        )
    _model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH) as f:
        _metadata = json.load(f)
    return _model, _metadata


def get_model():
    if _model is None:
        load()
    return _model


def get_metadata():
    if _metadata is None:
        load()
    return _metadata
