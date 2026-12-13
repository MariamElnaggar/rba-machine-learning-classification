from pathlib import Path
import duckdb
import time


PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "data" / "processed" / "rba_features.parquet"
)

OUTPUT_FILE = (
    PROJECT_DIR / "data" / "processed" /
    "rba_historical_features.parquet"
)

TEMP_FILE = (
    PROJECT_DIR / "data" / "temp" /
    "historical_stage1.parquet"
)

TEMP_DIR = PROJECT_DIR / "data" / "temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

print("Initializing DuckDB...", flush=True)

con = duckdb.connect()

con.execute("SET memory_limit = '10GB'")
con.execute("SET threads = 3")
con.execute("SET preserve_insertion_order = false")

con.execute(
    f"SET temp_directory = '{TEMP_DIR.as_posix()}'"
)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

input_path = INPUT_FILE.as_posix()
output_path = OUTPUT_FILE.as_posix()
temp_path = TEMP_FILE.as_posix()

print(f"Input: {INPUT_FILE}", flush=True)

schema = con.execute(
    f"""
    DESCRIBE
    SELECT *
    FROM read_parquet('{input_path}')
    """
).fetchall()

columns = {row[0] for row in schema}

required_columns = {
    "seq",
    "login_timestamp",
    "user_id",
    "country",
    "device_type",
    "browser_family",
    "os_family",
    "login_successful",
    "previous_login_count",
    "behavior_label",
}

missing = required_columns - columns

if missing:
    raise ValueError(
        f"Missing required columns: {sorted(missing)}"
    )

print("Input schema verified.", flush=True)

print("\nStage 1: Identifying first occurrences...", flush=True)

start_time = time.time()

if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

if TEMP_FILE.exists():
    TEMP_FILE.unlink()

con.execute(f"""
COPY (
    SELECT
        *,

        -- First successful occurrence of each country
        CASE
            WHEN login_successful = TRUE
             AND country IS NOT NULL
             AND country_rank = 1
            THEN 1 ELSE 0
        END AS first_country_flag,

        -- First successful occurrence of each device
        CASE
            WHEN login_successful = TRUE
             AND device_type IS NOT NULL
             AND device_rank = 1
            THEN 1 ELSE 0
        END AS first_device_flag,

        -- First successful occurrence of each browser
        CASE
            WHEN login_successful = TRUE
             AND browser_family IS NOT NULL
             AND browser_rank = 1
            THEN 1 ELSE 0
        END AS first_browser_flag,

        -- First successful occurrence of each OS
        CASE
            WHEN login_successful = TRUE
             AND os_family IS NOT NULL
             AND os_rank = 1
            THEN 1 ELSE 0
        END AS first_os_flag

    FROM (
        SELECT
            *,

            ROW_NUMBER() OVER (
                PARTITION BY
                    user_id,
                    CASE
                        WHEN login_successful = TRUE
                        THEN country
                        ELSE NULL
                    END
                ORDER BY seq
            ) AS country_rank,

            ROW_NUMBER() OVER (
                PARTITION BY
                    user_id,
                    CASE
                        WHEN login_successful = TRUE
                        THEN device_type
                        ELSE NULL
                    END
                ORDER BY seq
            ) AS device_rank,

            ROW_NUMBER() OVER (
                PARTITION BY
                    user_id,
                    CASE
                        WHEN login_successful = TRUE
                        THEN browser_family
                        ELSE NULL
                    END
                ORDER BY seq
            ) AS browser_rank,

            ROW_NUMBER() OVER (
                PARTITION BY
                    user_id,
                    CASE
                        WHEN login_successful = TRUE
                        THEN os_family
                        ELSE NULL
                    END
                ORDER BY seq
            ) AS os_rank

        FROM read_parquet('{input_path}')
    ) ranked
)
TO '{temp_path}'
(FORMAT PARQUET, COMPRESSION ZSTD)
""")

print(
    f"Stage 1 completed in "
    f"{(time.time() - start_time) / 60:.2f} minutes.",
    flush=True
)

print("\nStage 2: Calculating historical aggregates...", flush=True)

start_time = time.time()

con.execute(f"""
COPY (
    SELECT
        * EXCLUDE (
            first_country_flag,
            first_device_flag,
            first_browser_flag,
            first_os_flag
        ),

        -- Time since previous successful login
        CASE
            WHEN last_success_timestamp IS NOT NULL
            THEN DATE_DIFF(
                'second',
                last_success_timestamp,
                login_timestamp
            )
            ELSE NULL
        END AS seconds_since_last_success,

        -- Previous distinct countries
        COALESCE(
            SUM(first_country_flag) OVER (
                PARTITION BY user_id
                ORDER BY seq
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS previous_distinct_countries,

        -- Previous distinct devices
        COALESCE(
            SUM(first_device_flag) OVER (
                PARTITION BY user_id
                ORDER BY seq
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS previous_distinct_devices,

        -- Previous distinct browsers
        COALESCE(
            SUM(first_browser_flag) OVER (
                PARTITION BY user_id
                ORDER BY seq
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS previous_distinct_browsers,

        -- Previous distinct operating systems
        COALESCE(
            SUM(first_os_flag) OVER (
                PARTITION BY user_id
                ORDER BY seq
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS previous_distinct_os

    FROM (
        SELECT
            *,

            MAX(
                CASE
                    WHEN login_successful = TRUE
                    THEN login_timestamp
                    ELSE NULL
                END
            ) OVER (
                PARTITION BY user_id
                ORDER BY seq
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS last_success_timestamp

        FROM read_parquet('{temp_path}')
    ) historical
)
TO '{output_path}'
(FORMAT PARQUET, COMPRESSION ZSTD)
""")

print(
    f"Stage 2 completed in "
    f"{(time.time() - start_time) / 60:.2f} minutes.",
    flush=True
)

print("\nVerifying output...", flush=True)

input_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{input_path}')
""").fetchone()[0]

output_count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_parquet('{output_path}')
""").fetchone()[0]

print(f"Input records:  {input_count:,}", flush=True)
print(f"Output records: {output_count:,}", flush=True)

if input_count != output_count:
    raise RuntimeError("Record count mismatch!")

print("Record count validation passed.", flush=True)

if TEMP_FILE.exists():
    TEMP_FILE.unlink()

print("\nHistorical feature generation completed!", flush=True)
print(f"Output: {OUTPUT_FILE}", flush=True)

con.close()