import json
import time
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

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
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data" / "processed" / "model_train_90.parquet"
VALIDATION_FILE = ROOT / "data" / "processed" / "model_validation.parquet"
TEST_FILE = ROOT / "data" / "processed" / "model_test.parquet"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 50_000
EPOCHS = 5
RANDOM_STATE = 42
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)

CATEGORICAL_COLUMNS = [
    "country",
    "device_type",
    "browser_family",
    "os_family",
]

TIME_COLUMNS = ["login_hour", "login_day_of_week"]

HISTORICAL_COLUMNS = [
    "previous_login_count",
    "seconds_since_last_success",
    "previous_distinct_countries",
    "previous_distinct_devices",
    "previous_distinct_browsers",
    "previous_distinct_os",
]

LABEL_COLUMN = "behavior_label"

ALL_COLUMNS = (
    CATEGORICAL_COLUMNS
    + TIME_COLUMNS
    + HISTORICAL_COLUMNS
    + [LABEL_COLUMN]
)

MODELS = {
    "A": {
        "description": "Current authentication context",
        "categorical": True,
        "historical": False,
    },
    "B": {
        "description": "Current context and historical behavior",
        "categorical": True,
        "historical": True,
    },
    "C": {
        "description": "Historical behavior only",
        "categorical": False,
        "historical": True,
    },
}

for file_path in [TRAIN_FILE, VALIDATION_FILE, TEST_FILE]:
    if not file_path.exists():
        raise FileNotFoundError(f"Required file not found: {file_path}")

print("Initializing DuckDB...", flush=True)
con = duckdb.connect()
con.execute("SET memory_limit = '7GB'")
con.execute("SET threads = 2")

print("\nReading categorical vocabularies from training data...", flush=True)
categories = []

for column in CATEGORICAL_COLUMNS:
    values = con.execute(
        f"""
        SELECT DISTINCT CAST({column} AS VARCHAR)
        FROM read_parquet(?)
        WHERE {column} IS NOT NULL
        ORDER BY 1
        """,
        [str(TRAIN_FILE)],
    ).fetchall()

    values = [row[0] for row in values]
    values.append("__MISSING__")
    categories.append(sorted(set(values)))
    print(f"{column}: {len(categories[-1])} categories", flush=True)

encoder = OneHotEncoder(
    categories=categories,
    handle_unknown="ignore",
    sparse_output=True,
    dtype=np.float32,
)

dummy = np.array(
    [[category_list[0] for category_list in categories]],
    dtype=object,
)
encoder.fit(dummy)
print("Categorical encoder fitted.", flush=True)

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

        time_features = np.column_stack(
            [
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                np.sin(2 * np.pi * day / 7),
                np.cos(2 * np.pi * day / 7),
            ]
        ).astype(np.float32)

        feature_blocks.append(csr_matrix(time_features))

    if config["historical"]:
        history = df[HISTORICAL_COLUMNS].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float32)

        history = np.nan_to_num(
            history, nan=0.0, posinf=0.0, neginf=0.0
        )
        history = np.maximum(history, 0)

        history[:, 0] = np.log1p(history[:, 0]) / np.log1p(1000)
        history[:, 1] = np.log1p(history[:, 1]) / np.log1p(31_536_000)
        history[:, 2] = np.log1p(history[:, 2]) / np.log1p(250)
        history[:, 3] = np.log1p(history[:, 3]) / np.log1p(10)
        history[:, 4] = np.log1p(history[:, 4]) / np.log1p(100)
        history[:, 5] = np.log1p(history[:, 5]) / np.log1p(50)

        feature_blocks.append(csr_matrix(history))

    return hstack(feature_blocks, format="csr", dtype=np.float32)


def read_batches(file_path):
    parquet_file = pq.ParquetFile(file_path)
    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=ALL_COLUMNS,
    ):
        yield batch.to_pandas()

def train_model(model_name):
    print("\n" + "=" * 65, flush=True)
    print(f"TRAINING MODEL {model_name}: {MODELS[model_name]['description']}")
    print("=" * 65, flush=True)

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        random_state=RANDOM_STATE,
        learning_rate="optimal",
        average=True,
    )

    start_time = time.perf_counter()
    first_batch = True

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}", flush=True)
        batch_count = 0
        record_count = 0

        for df in read_batches(TRAIN_FILE):
            X = build_features(df, model_name)
            y = df[LABEL_COLUMN].to_numpy(dtype=np.int32)

            if first_batch:
                model.partial_fit(X, y, classes=np.array([0, 1]))
                first_batch = False
            else:
                model.partial_fit(X, y)

            batch_count += 1
            record_count += len(df)

            if batch_count % 50 == 0:
                print(
                    f"Processed {record_count:,} training records...",
                    flush=True,
                )

        print(f"Epoch records processed: {record_count:,}", flush=True)

    elapsed = (time.perf_counter() - start_time) / 60
    print(f"Model {model_name} training completed in {elapsed:.2f} minutes.")
    return model

def get_probabilities(model, model_name, file_path, dataset_name):
    y_true_batches = []
    probability_batches = []
    record_count = 0
    start_time = time.perf_counter()

    print(f"\nScoring {dataset_name} data for Model {model_name}...", flush=True)

    for batch_number, df in enumerate(read_batches(file_path), start=1):
        X = build_features(df, model_name)
        y = df[LABEL_COLUMN].to_numpy(dtype=np.int32)
        probabilities = model.predict_proba(X)[:, 1]

        y_true_batches.append(y)
        probability_batches.append(probabilities.astype(np.float32))
        record_count += len(df)

        if batch_number % 20 == 0:
            print(f"Scored {record_count:,} records...", flush=True)

    y_true = np.concatenate(y_true_batches)
    y_probability = np.concatenate(probability_batches)

    elapsed = (time.perf_counter() - start_time) / 60
    print(
        f"{dataset_name} scoring completed: {record_count:,} records "
        f"in {elapsed:.2f} minutes.",
        flush=True,
    )
    return y_true, y_probability


def optimize_threshold(y_true, probabilities, model_name):
    rows = []

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    for threshold in THRESHOLDS:
        predicted = (probabilities >= threshold).astype(np.int32)

        # Calculate confusion matrix values.
        tn = np.sum((y_true == 0) & (predicted == 0))
        fp = np.sum((y_true == 0) & (predicted == 1))
        fn = np.sum((y_true == 1) & (predicted == 0))
        tp = np.sum((y_true == 1) & (predicted == 1))

        # Calculate false positive and false negative rates.
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

        rows.append(
            {
                "model": model_name,
                "threshold": float(threshold),
                "accuracy": accuracy_score(y_true, predicted),
                "precision": precision_score(
                    y_true, predicted, zero_division=0
                ),
                "recall": recall_score(
                    y_true, predicted, zero_division=0
                ),
                "f1_score": f1_score(
                    y_true, predicted, zero_division=0
                ),
                "false_positive_rate": fpr,
                "false_negative_rate": fnr,
                "false_positives": int(fp),
                "false_negatives": int(fn),
            }
        )

    results_df = pd.DataFrame(rows)

    best_row = results_df.sort_values(
        ["f1_score", "precision", "recall", "threshold"],
        ascending=[False, False, False, True],
    ).iloc[0]

    best_threshold = float(best_row["threshold"])

    print(f"\nModel {model_name} validation threshold results:")
    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(f"\nSelected threshold for Model {model_name}: {best_threshold:.2f}")
    print(best_row.to_string())

    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["threshold"],
        results_df["precision"],
        marker="o",
        markersize=3,
        label="Precision",
    )

    plt.plot(
        results_df["threshold"],
        results_df["recall"],
        marker="o",
        markersize=3,
        label="Recall",
    )

    plt.plot(
        results_df["threshold"],
        results_df["f1_score"],
        marker="o",
        markersize=3,
        linewidth=2.5,
        label="F1-score",
    )

    plt.axvline(
        best_threshold,
        linestyle="--",
        label=f"Selected threshold = {best_threshold:.2f}",
    )

    plt.scatter(
        best_threshold,
        best_row["f1_score"],
        s=100,
        zorder=5,
        label=f"Best F1 = {best_row['f1_score']:.4f}",
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Metric Score")
    plt.ylim(0, 1.02)
    plt.xlim(float(THRESHOLDS.min()), float(THRESHOLDS.max()))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"threshold_metrics_model_{model_name}.png",
        dpi=300,
    )
    plt.close()

    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["threshold"],
        results_df["false_positive_rate"] * 100,
        marker="o",
        markersize=3,
        label="False Positive Rate",
    )

    plt.plot(
        results_df["threshold"],
        results_df["false_negative_rate"] * 100,
        marker="o",
        markersize=3,
        label="False Negative Rate",
    )

    plt.axvline(
        best_threshold,
        linestyle="--",
        label=f"Selected threshold = {best_threshold:.2f}",
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Error Rate (%)")
    plt.ylim(bottom=0)
    plt.xlim(float(THRESHOLDS.min()), float(THRESHOLDS.max()))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"threshold_error_rates_model_{model_name}.png",
        dpi=300,
    )
    plt.close()

    return results_df, best_threshold

def evaluate_test(y_true, probabilities, threshold, model_name):
    predicted = (probabilities >= threshold).astype(np.int32)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(
            precision_score(y_true, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predicted, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, predicted, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_true, predicted
        ).tolist(),
    }

    print("\n" + "=" * 65)
    print(f"FINAL TEST RESULTS: MODEL {model_name}")
    print(f"Threshold: {threshold:.2f}")
    print("=" * 65)
    print(
        classification_report(
            y_true,
            predicted,
            target_names=["Normal", "Anomalous"],
            zero_division=0,
        )
    )
    print("Confusion matrix:")
    print(np.array(metrics["confusion_matrix"]))

    for metric, value in metrics.items():
        if metric != "confusion_matrix":
            print(f"{metric:20s}: {value:.6f}")

    return metrics

all_threshold_results = []
optimized_thresholds = {}
final_test_results = {}

for model_name in MODELS:
    # Train only on the 90% chronological training partition.
    trained_model = train_model(model_name)

    # Tune threshold on validation data only.
    y_val, val_probabilities = get_probabilities(
        trained_model,
        model_name,
        VALIDATION_FILE,
        "validation",
    )

    threshold_df, best_threshold = optimize_threshold(
        y_val,
        val_probabilities,
        model_name,
    )

    all_threshold_results.append(threshold_df)
    optimized_thresholds[model_name] = best_threshold

    # Evaluate the selected threshold on the untouched test set.
    y_test, test_probabilities = get_probabilities(
        trained_model,
        model_name,
        TEST_FILE,
        "test",
    )

    test_metrics = evaluate_test(
        y_test,
        test_probabilities,
        best_threshold,
        model_name,
    )
    final_test_results[model_name] = test_metrics

    # Save new artifacts separately; preserve the original models.
    model_path = MODEL_DIR / (
        f"threshold_optimized_behavior_anomaly_model_{model_name}.joblib"
    )

    joblib.dump(
        {
            "model": trained_model,
            "encoder": encoder if MODELS[model_name]["categorical"] else None,
            "model_name": model_name,
            "description": MODELS[model_name]["description"],
            "threshold": best_threshold,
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
            ),
        },
        model_path,
    )
    print(f"Saved optimized model: {model_path}", flush=True)


threshold_results_df = pd.concat(
    all_threshold_results,
    ignore_index=True,
)
threshold_csv = REPORT_DIR / "threshold_results.csv"
threshold_results_df.to_csv(threshold_csv, index=False)

threshold_json = REPORT_DIR / "optimized_thresholds.json"
with open(threshold_json, "w") as file:
    json.dump(
        {
            "thresholds": optimized_thresholds,
            "selection_metric": "validation_f1_score",
            "threshold_candidates": THRESHOLDS.tolist(),
        },
        file,
        indent=4,
    )

test_json = REPORT_DIR / "threshold_optimized_test_results.json"
with open(test_json, "w") as file:
    json.dump(final_test_results, file, indent=4)


comparison_metrics = ["accuracy", "precision", "recall", "f1_score"]

model_labels = [
    f"Model {MODELS[name]['description']}\n({optimized_thresholds[name]:.2f})"
    for name in MODELS
]

x = np.arange(len(MODELS))
width = 0.19

plt.figure(figsize=(12, 7))

for index, metric in enumerate(comparison_metrics):
    values = [final_test_results[name][metric] for name in MODELS]

    bars = plt.bar(
        x + (index - 1.5) * width,
        values,
        width,
        label=metric.replace("_", " ").title(),
    )

    # Add the actual metric value above each bar.
    for bar, value in zip(bars, values):
        plt.annotate(
            f"{value:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
        )

plt.xticks(x, model_labels)
plt.ylabel("Score")
plt.ylim(0, 1.12)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "optimized_threshold_model_comparison.png",
    dpi=300,
)
plt.close()


print("\n" + "=" * 65)
print("THRESHOLD OPTIMIZATION COMPLETED")
print("=" * 65)

for model_name in MODELS:
    metrics = final_test_results[model_name]
    print(f"\nModel {model_name}: {MODELS[model_name]['description']}")
    print(f"Selected threshold: {optimized_thresholds[model_name]:.2f}")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"PR-AUC   : {metrics['pr_auc']:.4f}")

print("\nSaved threshold results:", threshold_csv)
print("Saved selected thresholds:", threshold_json)
print("Saved final test metrics:", test_json)
print("Saved plots in:", FIGURE_DIR)

con.close()