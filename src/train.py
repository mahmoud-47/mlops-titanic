"""Train the titanic survival model and log it to MLflow.

Same idea as notebook/train.ipynb, but the cleaning logic is now a real
sklearn Pipeline (so it travels with the model instead of living in a
notebook cell), and every run is tracked instead of silently overwriting
a local file.
"""

import os
import subprocess
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "titanic.csv"

EXPERIMENT_NAME = "titanic-survival"
MODEL_NAME = "titanic-survival"

NUMERIC_FEATURES = ["Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked"]
TARGET = "Survived"

N_ESTIMATORS = 200
MAX_DEPTH = 7
TEST_SIZE = 0.2
RANDOM_STATE = 42



def get_git_sha():
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        )
        return sha.decode().strip()
    except Exception:
        return "unknown"


def build_pipeline():
    numeric_transformer = SimpleImputer(strategy="median")
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, random_state=RANDOM_STATE
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("classifier", classifier)])


def main():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = build_pipeline()

    with mlflow.start_run() as run:
        mlflow.set_tag("git_commit", get_git_sha())
        mlflow.set_tag("data_file", DATA_PATH.name)

        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("max_depth", MAX_DEPTH)
        mlflow.log_param("test_size", TEST_SIZE)

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        signature = infer_signature(X_test, preds)
        mlflow.sklearn.log_model(
            pipeline,
            artifact_path="model",
            signature=signature,
            input_example=X_test.head(3),
        )

        print(f"run_id: {run.info.run_id}")
        print(f"accuracy: {accuracy:.4f}")
        print(f"f1_score: {f1:.4f}")

        model_uri = f"runs:/{run.info.run_id}/model"
        registered = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)

        client = MlflowClient()
        try:
            champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
            champion_f1 = client.get_run(champion.run_id).data.metrics.get("f1_score")
            should_promote = champion_f1 is None or f1 > champion_f1
            if not should_promote:
                print(
                    f"not promoted: new f1 {f1:.4f} did not beat current "
                    f"champion f1 {champion_f1:.4f} (version {champion.version})"
                )
        except MlflowException:
            should_promote = True

        if should_promote:
            client.set_registered_model_alias(
                name=MODEL_NAME, alias="champion", version=registered.version
            )
            print(f"promoted {MODEL_NAME} version {registered.version} to champion (f1 {f1:.4f})")


if __name__ == "__main__":
    main()
