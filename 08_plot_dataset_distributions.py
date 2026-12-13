
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

HISTORICAL_FILE = DATA_DIR / "rba_historical_features.parquet"
TRAIN_FILE = DATA_DIR / "model_train.parquet"
TEST_FILE = DATA_DIR / "model_test.parquet"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Read counts directly from Parquet using DuckDB
# --------------------------------------------------

con = duckdb.connect()

print("Reading dataset statistics...")

# Original dataset composition and behavioral labels
dataset_stats = con.execute("""
    SELECT
        COUNT(*) AS total_records,
        SUM(CASE WHEN behavior_label IS NOT NULL THEN 1 ELSE 0 END)
            AS eligible_records,
        SUM(CASE WHEN behavior_label IS NULL THEN 1 ELSE 0 END)
            AS insufficient_history,
        SUM(CASE WHEN behavior_label = 0 THEN 1 ELSE 0 END)
            AS normal_records,
        SUM(CASE WHEN behavior_label = 1 THEN 1 ELSE 0 END)
            AS anomalous_records
    FROM read_parquet(?)
""", [str(HISTORICAL_FILE)]).fetchone()

(
    total_records,
    eligible_records,
    insufficient_history,
    normal_records,
    anomalous_records
) = dataset_stats


# Training dataset statistics
train_stats = con.execute("""
    SELECT
        COUNT(*) AS total,
        SUM(CASE WHEN behavior_label = 0 THEN 1 ELSE 0 END)
            AS normal,
        SUM(CASE WHEN behavior_label = 1 THEN 1 ELSE 0 END)
            AS anomalous
    FROM read_parquet(?)
""", [str(TRAIN_FILE)]).fetchone()

train_total, train_normal, train_anomalous = train_stats


# Testing dataset statistics
test_stats = con.execute("""
    SELECT
        COUNT(*) AS total,
        SUM(CASE WHEN behavior_label = 0 THEN 1 ELSE 0 END)
            AS normal,
        SUM(CASE WHEN behavior_label = 1 THEN 1 ELSE 0 END)
            AS anomalous
    FROM read_parquet(?)
""", [str(TEST_FILE)]).fetchone()

test_total, test_normal, test_anomalous = test_stats

con.close()


# --------------------------------------------------
# Print extracted statistics
# --------------------------------------------------

print("\nDataset statistics")
print("------------------")
print(f"Total records:          {total_records:,}")
print(f"Eligible records:       {eligible_records:,}")
print(f"Insufficient history:   {insufficient_history:,}")
print(f"Normal records:         {normal_records:,}")
print(f"Anomalous records:      {anomalous_records:,}")

print("\nTraining and testing statistics")
print("--------------------------------")
print(f"Training records:       {train_total:,}")
print(f"  Normal:               {train_normal:,}")
print(f"  Anomalous:            {train_anomalous:,}")
print(f"Testing records:        {test_total:,}")
print(f"  Normal:               {test_normal:,}")
print(f"  Anomalous:            {test_anomalous:,}")

plt.figure(figsize=(8, 6))

plt.pie(
    [eligible_records, insufficient_history],
    labels=["Eligible records", "Insufficient history"],
    autopct="%1.1f%%",
    startangle=90
)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "figure_1_dataset_composition.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(8, 6))

bars = plt.bar(
    ["Normal", "Anomalous"],
    [normal_records, anomalous_records]
)

plt.ylabel("Number of Login Records")

plt.bar_label(
    bars,
    labels=[f"{normal_records:,}", f"{anomalous_records:,}"]
)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "figure_2_behavioral_label_distribution.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(8, 6))

bars = plt.bar(
    ["Training", "Testing"],
    [train_total, test_total]
)

plt.ylabel("Number of Login Records")

plt.bar_label(
    bars,
    labels=[f"{train_total:,}", f"{test_total:,}"]
)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "figure_3_train_test_distribution.png",
    dpi=300
)
plt.close()

plt.figure(figsize=(8, 6))

x = ["Training", "Testing"]

plt.bar(
    x,
    [train_normal, test_normal],
    label="Normal"
)

plt.bar(
    x,
    [train_anomalous, test_anomalous],
    bottom=[train_normal, test_normal],
    label="Anomalous"
)

plt.ylabel("Number of Login Records")
plt.legend()

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "figure_4_train_test_class_distribution.png",
    dpi=300
)
plt.close()


print("\nFigures generated successfully:")
for figure in sorted(FIGURE_DIR.glob("figure_*.png")):
    print(f"  {figure}")

print("\nAll figures saved to:", FIGURE_DIR)