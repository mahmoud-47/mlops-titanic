import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from train import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    NUMERIC_FEATURES,
    TARGET,
    build_pipeline,
    get_git_sha,
)


def test_data_file_exists():
    assert DATA_PATH.exists()


def test_pipeline_handles_missing_values_and_learns_signal():
    df = pd.read_csv(DATA_PATH)
    assert df["Age"].isna().any()

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, preds)
    assert accuracy > 0.75


def test_get_git_sha_returns_a_string():
    sha = get_git_sha()
    assert isinstance(sha, str)
    assert len(sha) > 0
