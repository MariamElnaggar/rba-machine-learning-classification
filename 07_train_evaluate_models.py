import json
import time
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data" / "processed" / "model_train.parquet"
TEST_FILE = ROOT / "data" / "processed" / "model_test.parquet"

MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 50_000
EPOCHS = 5
RANDOM_STATE = 42

CATEGORICAL_COLUMNS = [
    "country",
    "device_type",
    "browser_family",
    "os_family"
]

TIME_COLUMNS = [
    "login_hour",
    "login_day_of_week"
]

HISTORICAL_COLUMNS = [
    "previous_login_count",
    "seconds_since_last_success",
    "previous_distinct_countries",
    "previous_distinct_devices",
    "previous_distinct_browsers",
    "previous_distinct_os"
]

LABEL_COLUMN = "behavior_label"

ALL_COLUMNS = (
    CATEGORICAL_COLUMNS
    + TIME_COLUMNS
    + HISTORICAL_COLUMNS
    + [LABEL_COLUMN]
)

MODELS = {
    "Current authentication context": {
        "description": "Current authentication context",
        "categorical": True,
        "historical": False
    },
    "Current context and historical behavior": {
        "description": "Current context and historical behavior",
        "categorical": True,
        "historical": True
    },
    "Historical Data only": {
        "description": "Historical behavior only",
        "categorical": False,
        "historical": True
    }
}

print("\nInitializing DuckDB...")

con = duckdb.connect()
con.execute("SET memory_limit = '7GB'")
con.execute("SET threads = 2")

if not TRAIN_FILE.exists() or not TEST_FILE.exists():
    raise FileNotFoundError("Training or testing Parquet file not found.")

print("Reading categorical vocabularies...")

categories = []

for column in CATEGORICAL_COLUMNS:

    values = con.execute(
        f"""
        SELECT DISTINCT CAST({column} AS VARCHAR)
        FROM read_parquet(?)
        WHERE {column} IS NOT NULL
        ORDER BY 1
        """,
        [str(TRAIN_FILE)]
    ).fetchall()

    values = [row[0] for row in values]
    values.append("__MISSING__")
    values = sorted(set(values))

    categories.append(values)

    print(f"{column}: {len(values)} categories")

print("\nInitializing categorical encoder...")

encoder = OneHotEncoder(
    categories=categories,
    handle_unknown="ignore",
    sparse_output=True,
    dtype=np.float32
)

dummy = np.array(
    [[category_list[0] for category_list in categories]],
    dtype=object
)

encoder.fit(dummy)

print("Categorical encoder initialized.")

def build_features(df, model_name):

    config = MODELS[model_name]

    feature_blocks = []

    if config["categorical"]:

        categorical_data = df[CATEGORICAL_COLUMNS].copy()

        for column in CATEGORICAL_COLUMNS:
            categorical_data[column] = (
                categorical_data[column]
                .fillna("__MISSING__")
                .astype(str)
            )

        categorical_matrix = encoder.transform(
            categorical_data.to_numpy(dtype=object)
        )

        feature_blocks.append(categorical_matrix)

        hour = pd.to_numeric(
            df["login_hour"], errors="coerce"
        ).fillna(0).to_numpy(dtype=np.float32)

        day = pd.to_numeric(
            df["login_day_of_week"], errors="coerce"
        ).fillna(0).to_numpy(dtype=np.float32)

        time_features = np.column_stack([
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * day / 7),
            np.cos(2 * np.pi * day / 7)
        ]).astype(np.float32)

        feature_blocks.append(csr_matrix(time_features))

    if config["historical"]:

        history = df[HISTORICAL_COLUMNS].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float32)

        history = np.nan_to_num(
            history,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        history = np.maximum(history, 0)

        history[:, 0] = (
            np.log1p(history[:, 0]) / np.log1p(1000)
        )

        history[:, 1] = (
            np.log1p(history[:, 1]) / np.log1p(31_536_000)
        )

        history[:, 2] = (
            np.log1p(history[:, 2]) / np.log1p(250)
        )

        history[:, 3] = (
            np.log1p(history[:, 3]) / np.log1p(10)
        )

        history[:, 4] = (
            np.log1p(history[:, 4]) / np.log1p(100)
        )

        history[:, 5] = (
            np.log1p(history[:, 5]) / np.log1p(50)
        )

        feature_blocks.append(csr_matrix(history))

    return hstack(feature_blocks, format="csr", dtype=np.float32)

def read_batches(file_path):

    parquet_file = pq.ParquetFile(file_path)

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=ALL_COLUMNS
    ):
        yield batch.to_pandas()

def train_model(model_name):

    print("\n" + "=" * 60)
    print(f"TRAINING MODEL {model_name}")
    print(MODELS[model_name]["description"])
    print("=" * 60)

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        random_state=RANDOM_STATE,
        learning_rate="optimal",
        average=True
    )

    start_time = time.perf_counter()
    first_batch = True

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        batch_count = 0
        record_count = 0

        for df in read_batches(TRAIN_FILE):

            X = build_features(df, model_name)

            y = df[LABEL_COLUMN].to_numpy(dtype=np.int32)

            if first_batch:
                model.partial_fit(
                    X,
                    y,
                    classes=np.array([0, 1])
                )
                first_batch = False
            else:
                model.partial_fit(X, y)

            batch_count += 1
            record_count += len(df)

            if batch_count % 50 == 0:
                print(
                    f"Processed {record_count:,} training records..."
                )

        print(f"Epoch records processed: {record_count:,}")

    elapsed = (time.perf_counter() - start_time) / 60

    print(f"\nModel {model_name} training completed.")
    print(f"Training time: {elapsed:.2f} minutes")

    return model

def evaluate_model(model, model_name):

    print("\n" + "=" * 60)
    print(f"EVALUATING MODEL {model_name}")
    print("=" * 60)

    y_true_batches = []
    y_probability_batches = []

    batch_count = 0
    record_count = 0

    start_time = time.perf_counter()

    for df in read_batches(TEST_FILE):

        X = build_features(df, model_name)

        y = df[LABEL_COLUMN].to_numpy(dtype=np.int32)

        probabilities = model.predict_proba(X)[:, 1]

        y_true_batches.append(y)
        y_probability_batches.append(
            probabilities.astype(np.float32)
        )

        batch_count += 1
        record_count += len(df)

        if batch_count % 20 == 0:
            print(f"Evaluated {record_count:,} records...")

    y_true = np.concatenate(y_true_batches)
    y_probability = np.concatenate(y_probability_batches)

    y_predicted = (y_probability >= 0.5).astype(np.int32)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_predicted)),
        "precision": float(
            precision_score(y_true, y_predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_predicted, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_predicted, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_probability)
        ),
        "pr_auc": float(
            average_precision_score(y_true, y_probability)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_predicted
        ).tolist()
    }

    elapsed = (time.perf_counter() - start_time) / 60

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_predicted,
            target_names=["Normal", "Anomalous"],
            zero_division=0
        )
    )

    print("Confusion matrix:")
    print(np.array(metrics["confusion_matrix"]))

    print("\nEvaluation metrics:")

    for metric, value in metrics.items():

        if metric != "confusion_matrix":
            print(f"{metric:20s}: {value:.6f}")

    print(f"\nEvaluation records: {record_count:,}")
    print(f"Evaluation time: {elapsed:.2f} minutes")

    return metrics

results = {}

for model_name in MODELS:

    trained_model = train_model(model_name)

    metrics = evaluate_model(
        trained_model,
        model_name
    )

    results[model_name] = metrics

    model_path = (
        MODEL_DIR / f"behavior_anomaly_model_{model_name}.joblib"
    )

    joblib.dump(
        {
            "model": trained_model,
            "encoder": encoder if MODELS[model_name]["categorical"] else None,
            "model_name": model_name,
            "description": MODELS[model_name]["description"],
            "categorical_columns": (
                CATEGORICAL_COLUMNS
                if MODELS[model_name]["categorical"]
                else []
            ),
            "historical_columns": (
                HISTORICAL_COLUMNS
                if MODELS[model_name]["historical"]
                else []
            ),
            "time_columns": (
                TIME_COLUMNS
                if MODELS[model_name]["categorical"]
                else []
            )
        },
        model_path
    )

    print(f"\nSaved model: {model_path}")

results_path = MODEL_DIR / "model_evaluation_results.json"

with open(results_path, "w") as file:
    json.dump(results, file, indent=4)

print("\n" + "=" * 60)
print("MODEL TRAINING AND EVALUATION COMPLETED")
print("=" * 60)

print("\nFinal model comparison:")

for model_name, metrics in results.items():

    print(f"\nModel {model_name}: {MODELS[model_name]['description']}")

    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"PR-AUC   : {metrics['pr_auc']:.4f}")

print("\nSaved evaluation results:", results_path)

con.close()
