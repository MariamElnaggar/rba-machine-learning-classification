from pathlib import Path
import duckdb
import time

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed" /
    "rba_historical_features.parquet"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
TRAIN_FILE = OUTPUT_DIR / "model_train.parquet"
TEST_FILE = OUTPUT_DIR / "model_test.parquet"

TEMP_DIR = PROJECT_DIR / "data" / "temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Initializing DuckDB...", flush=True)

con = duckdb.connect()

con.execute("SET memory_limit = '7GB'")
con.execute("SET threads = 2")
con.execute("SET preserve_insertion_order = false")
con.execute(
    f"SET temp_directory = '{TEMP_DIR.as_posix()}'"
)

input_path = INPUT_FILE.as_posix()
train_path = TRAIN_FILE.as_posix()
test_path = TEST_FILE.as_posix()

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

print("Checking input schema...", flush=True)

schema = con.execute(f"""
    DESCRIBE
    SELECT *
    FROM read_parquet('{input_path}')
""").fetchall()

columns = {row[0] for row in schema}

required_columns = {
    "seq",
    "login_timestamp",
    "user_id",
    "country",
    "device_type",
    "browser_family",
    "os_family",
    "login_hour",
    "login_day_of_week",
    "previous_login_count",
    "seconds_since_last_success",
    "previous_distinct_countries",
    "previous_distinct_devices",
    "previous_distinct_browsers",
    "previous_distinct_os",
    "behavior_label",
}

missing = required_columns - columns

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )

print("Input schema verified.", flush=True)

print("\nCounting eligible records...", flush=True)

eligible_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{input_path}')
    WHERE behavior_label IS NOT NULL
""").fetchone()[0]

print(
    f"Eligible records: {eligible_count:,}",
    flush=True
)

print("\nCalculating 80th percentile time cutoff...", flush=True)

start_time = time.time()

cutoff_epoch = con.execute(f"""
    SELECT approx_quantile(
        epoch(login_timestamp),
        0.80
    )
    FROM read_parquet('{input_path}')
    WHERE behavior_label IS NOT NULL
""").fetchone()[0]

if cutoff_epoch is None:
    raise RuntimeError("Could not calculate time cutoff.")

cutoff_timestamp = con.execute("""
    SELECT make_timestamp(CAST(? AS BIGINT) * 1000000)
""", [int(cutoff_epoch)]).fetchone()[0]

print(
    f"Chronological cutoff: {cutoff_timestamp}",
    flush=True
)

print(
    f"Cutoff calculation completed in "
    f"{(time.time() - start_time) / 60:.2f} minutes.",
    flush=True
)

model_columns = """
    behavior_label,

    country,
    device_type,
    browser_family,
    os_family,

    login_hour,
    login_day_of_week,

    previous_login_count,
    seconds_since_last_success,

    previous_distinct_countries,
    previous_distinct_devices,
    previous_distinct_browsers,
    previous_distinct_os
"""

print("\nCreating training dataset...", flush=True)

start_time = time.time()

if TRAIN_FILE.exists():
    TRAIN_FILE.unlink()

con.execute(f"""
    COPY (
        SELECT
            {model_columns}
        FROM read_parquet('{input_path}')
        WHERE behavior_label IS NOT NULL
          AND epoch(login_timestamp) <= ?
    )
    TO '{train_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""", [cutoff_epoch])

train_time = time.time() - start_time

print(
    f"Training dataset created in "
    f"{train_time / 60:.2f} minutes.",
    flush=True
)

print("\nCreating testing dataset...", flush=True)

start_time = time.time()

if TEST_FILE.exists():
    TEST_FILE.unlink()

con.execute(f"""
    COPY (
        SELECT
            {model_columns}
        FROM read_parquet('{input_path}')
        WHERE behavior_label IS NOT NULL
          AND epoch(login_timestamp) > ?
    )
    TO '{test_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""", [cutoff_epoch])

test_time = time.time() - start_time

print(
    f"Testing dataset created in "
    f"{test_time / 60:.2f} minutes.",
    flush=True
)

print("\nVerifying dataset split...", flush=True)

train_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{train_path}')
""").fetchone()[0]

test_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{test_path}')
""").fetchone()[0]

combined_count = train_count + test_count

print(f"Eligible records: {eligible_count:,}")
print(f"Training records: {train_count:,}")
print(f"Testing records:  {test_count:,}")
print(f"Combined records: {combined_count:,}")

print(
    f"Training proportion: "
    f"{train_count / combined_count * 100:.2f}%"
)

print(
    f"Testing proportion: "
    f"{test_count / combined_count * 100:.2f}%"
)

if combined_count != eligible_count:
    raise RuntimeError(
        "Training and testing record counts do not match "
        "the eligible record count!"
    )

train_max = con.execute(f"""
    SELECT MAX(epoch(login_timestamp))
    FROM read_parquet('{input_path}')
    WHERE behavior_label IS NOT NULL
      AND epoch(login_timestamp) <= ?
""", [cutoff_epoch]).fetchone()[0]

test_min = con.execute(f"""
    SELECT MIN(epoch(login_timestamp))
    FROM read_parquet('{input_path}')
    WHERE behavior_label IS NOT NULL
      AND epoch(login_timestamp) > ?
""", [cutoff_epoch]).fetchone()[0]

if train_max is not None and test_min is not None:
    if train_max > test_min:
        raise RuntimeError(
            "Chronological separation validation failed!"
        )

print("Chronological separation validation passed.")

print("\nTraining label distribution:", flush=True)

train_labels = con.execute(f"""
    SELECT
        behavior_label,
        COUNT(*) AS records
    FROM read_parquet('{train_path}')
    GROUP BY behavior_label
    ORDER BY behavior_label
""").fetchall()

for label, count in train_labels:
    print(f"Label {label}: {count:,}")

print("\nTesting label distribution:", flush=True)

test_labels = con.execute(f"""
    SELECT
        behavior_label,
        COUNT(*) AS records
    FROM read_parquet('{test_path}')
    GROUP BY behavior_label
    ORDER BY behavior_label
""").fetchall()

for label, count in test_labels:
    print(f"Label {label}: {count:,}")

print("\n========== DATA PREPARATION SUMMARY ==========")
print(f"Training file: {TRAIN_FILE}")
print(f"Testing file:  {TEST_FILE}")
print(f"Training records: {train_count:,}")
print(f"Testing records:  {test_count:,}")
print("Record count validation: PASS")
print("Chronological separation: PASS")
print("==============================================")

con.close()
