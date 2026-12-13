from pathlib import Path
import duckdb
import time

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed" /
    "rba_historical_features.parquet"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
TEMP_DIR = PROJECT_DIR / "data" / "temp"

TRAIN_FILE = OUTPUT_DIR / "model_train_90.parquet"
VALIDATION_FILE = OUTPUT_DIR / "model_validation.parquet"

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
validation_path = VALIDATION_FILE.as_posix()

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

print("\nChecking input schema...", flush=True)

schema = con.execute(f"""
    DESCRIBE
    SELECT *
    FROM read_parquet('{input_path}')
""").fetchall()

columns = {row[0] for row in schema}

required_columns = {
    "login_timestamp",
    "behavior_label",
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
    "previous_distinct_os"
}

missing = required_columns - columns

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )

print("Input schema verified.", flush=True)

print("\nCalculating original 80% cutoff...", flush=True)

original_cutoff = con.execute(f"""
    SELECT approx_quantile(
        epoch(login_timestamp),
        0.80
    )
    FROM read_parquet('{input_path}')
    WHERE behavior_label IS NOT NULL
""").fetchone()[0]

if original_cutoff is None:
    raise RuntimeError("Could not calculate original cutoff.")

print("\nCalculating 90/10 validation cutoff...", flush=True)

start_time = time.time()

validation_cutoff = con.execute(f"""
    SELECT approx_quantile(
        epoch(login_timestamp),
        0.90
    )
    FROM read_parquet('{input_path}')
    WHERE behavior_label IS NOT NULL
      AND epoch(login_timestamp) <= ?
""", [original_cutoff]).fetchone()[0]

if validation_cutoff is None:
    raise RuntimeError("Could not calculate validation cutoff.")

cutoff_timestamp = con.execute("""
    SELECT make_timestamp(CAST(? AS BIGINT) * 1000000)
""", [int(validation_cutoff)]).fetchone()[0]

print(f"Validation cutoff: {cutoff_timestamp}", flush=True)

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

print("\nCreating 90% training dataset...", flush=True)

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
          AND epoch(login_timestamp) <= ?
    )
    TO '{train_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""", [validation_cutoff, original_cutoff])

print(
    f"Training dataset created in "
    f"{(time.time() - start_time) / 60:.2f} minutes.",
    flush=True
)

print("\nCreating validation dataset...", flush=True)

start_time = time.time()

if VALIDATION_FILE.exists():
    VALIDATION_FILE.unlink()

con.execute(f"""
    COPY (
        SELECT
            {model_columns}
        FROM read_parquet('{input_path}')
        WHERE behavior_label IS NOT NULL
          AND epoch(login_timestamp) > ?
          AND epoch(login_timestamp) <= ?
    )
    TO '{validation_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD)
""", [validation_cutoff, original_cutoff])

print(
    f"Validation dataset created in "
    f"{(time.time() - start_time) / 60:.2f} minutes.",
    flush=True
)

print("\nVerifying datasets...", flush=True)

train_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{train_path}')
""").fetchone()[0]

validation_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{validation_path}')
""").fetchone()[0]

original_train_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{input_path}')
    WHERE behavior_label IS NOT NULL
      AND epoch(login_timestamp) <= ?
""", [original_cutoff]).fetchone()[0]

combined_count = train_count + validation_count

print(f"Original training records: {original_train_count:,}")
print(f"90% training records:      {train_count:,}")
print(f"10% validation records:    {validation_count:,}")
print(f"Combined records:          {combined_count:,}")

print(
    f"Training proportion: "
    f"{train_count / combined_count * 100:.2f}%"
)

print(
    f"Validation proportion: "
    f"{validation_count / combined_count * 100:.2f}%"
)

if combined_count != original_train_count:
    raise RuntimeError("Record count validation failed!")

print("\nVerifying chronological separation...", flush=True)

train_max = con.execute(f"""
    SELECT MAX(epoch(login_timestamp))
    FROM read_parquet('{input_path}')
    WHERE behavior_label IS NOT NULL
      AND epoch(login_timestamp) <= ?
      AND epoch(login_timestamp) <= ?
""", [validation_cutoff, original_cutoff]).fetchone()[0]

validation_min = con.execute(f"""
    SELECT MIN(epoch(login_timestamp))
    FROM read_parquet('{input_path}')
    WHERE behavior_label IS NOT NULL
      AND epoch(login_timestamp) > ?
      AND epoch(login_timestamp) <= ?
""", [validation_cutoff, original_cutoff]).fetchone()[0]

if train_max is not None and validation_min is not None:
    if train_max > validation_min:
        raise RuntimeError(
            "Chronological separation validation failed!"
        )

print(f"Last training timestamp: {train_max}")
print(f"First validation timestamp: {validation_min}")

print("Chronological separation validation passed.")


for name, file_path in [
    ("Training", train_path),
    ("Validation", validation_path)
]:

    print(f"\n{name} label distribution:")

    labels = con.execute(f"""
        SELECT
            behavior_label,
            COUNT(*) AS records
        FROM read_parquet('{file_path}')
        GROUP BY behavior_label
        ORDER BY behavior_label
    """).fetchall()

    for label, count in labels:
        print(f"Label {label}: {count:,}")

print("\n========== VALIDATION SPLIT SUMMARY ==========")
print(f"Training file:   {TRAIN_FILE}")
print(f"Validation file: {VALIDATION_FILE}")
print(f"Training records:   {train_count:,}")
print(f"Validation records: {validation_count:,}")
print("Record count validation: PASS")
print("Chronological separation: PASS")
print("==============================================")

con.close()