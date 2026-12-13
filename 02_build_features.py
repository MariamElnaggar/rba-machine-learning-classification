from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "rba-dataset" / "rba-dataset.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
TEMP_DIR = OUTPUT_DIR / "duckdb_temp"

DB_PATH = OUTPUT_DIR / "rba_features.duckdb"
PARQUET_PATH = OUTPUT_DIR / "rba_features.parquet"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)

if not CSV_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {CSV_PATH}")

con = duckdb.connect(str(DB_PATH))

con.execute("SET memory_limit = '8GB'")
con.execute("SET threads = 4")
con.execute(f"SET temp_directory = '{TEMP_DIR.as_posix()}'")

csv_path = CSV_PATH.as_posix().replace("'", "''")
parquet_path = PARQUET_PATH.as_posix().replace("'", "''")

print("Step 1: Creating base authentication table...", flush=True)

con.execute(f"""
CREATE OR REPLACE TABLE base AS

SELECT
    CAST("index" AS BIGINT) AS seq,
    "Login Timestamp" AS login_timestamp,
    "User ID" AS user_id,

    NULLIF(NULLIF(TRIM("Country"), ''), '-') AS country,

    NULLIF(NULLIF(TRIM("Device Type"), ''), '-') AS device_type,

    NULLIF(NULLIF(TRIM("ASN"::VARCHAR), ''), '-') AS asn,

    CASE
    WHEN LOWER("Browser Name and Version") LIKE '%edge%'
        THEN 'Edge'

    WHEN LOWER("Browser Name and Version") LIKE '%opera%'
        THEN 'Opera'

    WHEN LOWER("Browser Name and Version") LIKE '%samsung%'
        THEN 'Samsung Browser'

    WHEN LOWER("Browser Name and Version") LIKE '%firefox%'
        THEN 'Firefox'

    WHEN LOWER("Browser Name and Version") LIKE '%chrome%'
        THEN 'Chrome'

    WHEN LOWER("Browser Name and Version") LIKE '%safari%'
        THEN 'Safari'

    WHEN LOWER("Browser Name and Version") LIKE '%miuibrowser%'
        THEN 'Miui Browser'

    WHEN LOWER("Browser Name and Version") LIKE '%ie mobile%'
        THEN 'Internet Explorer Mobile'

    WHEN LOWER("Browser Name and Version") LIKE '%android%'
        THEN 'Android Browser'

    WHEN LOWER("Browser Name and Version") LIKE '%snapchat%'
        THEN 'Snapchat'

    WHEN LOWER("Browser Name and Version") LIKE '%zipppbot%'
        THEN 'ZipppBot'

    WHEN LOWER("Browser Name and Version") LIKE '%startmebot%'
        THEN 'Startmebot'

    WHEN LOWER("Browser Name and Version") LIKE '%awariosmartbot%'
        THEN 'AwarioSmartBot'

    WHEN LOWER("Browser Name and Version") LIKE '%linkbot%'
        THEN 'Linkbot'

    WHEN LOWER("Browser Name and Version") LIKE '%vlc%'
        THEN 'VLC'

    WHEN "Browser Name and Version" IS NULL
        OR TRIM("Browser Name and Version") IN ('', '-')
        THEN NULL

    ELSE 'Other'
END AS browser_family,

    CASE
    WHEN LOWER("OS Name and Version") LIKE '%ios%'
        THEN 'iOS'

    WHEN LOWER("OS Name and Version") LIKE '%android%'
        THEN 'Android'

    WHEN LOWER("OS Name and Version") LIKE '%windows%'
        THEN 'Windows'

    WHEN LOWER("OS Name and Version") LIKE '%mac%'
        THEN 'MacOS'

    WHEN LOWER("OS Name and Version") LIKE '%chrome os%'
        THEN 'Chrome OS'

    WHEN LOWER("OS Name and Version") LIKE '%chromecast%'
        THEN 'Chromecast'

    WHEN LOWER("OS Name and Version") LIKE '%linux%'
        OR LOWER("OS Name and Version") LIKE '%ubuntu%'
        OR LOWER("OS Name and Version") LIKE '%fedora%'
        THEN 'Linux'

    WHEN LOWER("OS Name and Version") LIKE '%blackberry%'
        THEN 'BlackBerry OS'

    WHEN LOWER("OS Name and Version") LIKE '%meego%'
        THEN 'MeeGo'

    WHEN "OS Name and Version" IS NULL
        OR TRIM("OS Name and Version") IN ('', '-')
        THEN NULL

    ELSE 'Other'
END AS os_family,

    EXTRACT(HOUR FROM "Login Timestamp") AS login_hour,

    EXTRACT(DOW FROM "Login Timestamp") AS login_day_of_week,

    "Login Successful" AS login_successful

FROM read_csv_auto('{csv_path}')
""")

print("Base table created.", flush=True)

print("Step 2: Calculating historical login counts...", flush=True)

con.execute("""
CREATE OR REPLACE TABLE login_history AS

SELECT
    *,

    COALESCE(
        SUM(
            CASE
                WHEN login_successful THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY user_id
            ORDER BY seq
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ),
        0
    ) AS previous_login_count

FROM base
""")

print("Historical login counts calculated.", flush=True)

print("Step 3: Building historical user profiles...", flush=True)

attributes = [
    ("country", "first_country"),
    ("device_type", "first_device"),
    ("browser_family", "first_browser"),
    ("os_family", "first_os"),
]

for attribute, table_name in attributes:

    print(f"Building {table_name}...", flush=True)

    con.execute(f"""
    CREATE OR REPLACE TABLE {table_name} AS

    SELECT
        user_id,
        {attribute},
        MIN(seq) AS first_seen_seq

    FROM base

    WHERE login_successful = TRUE
      AND {attribute} IS NOT NULL

    GROUP BY user_id, {attribute}
    """)

print("Step 4: Generating behavioral indicators...", flush=True)

con.execute("""
CREATE OR REPLACE TABLE behavioral_features AS

SELECT
    l.*,

    CASE
        WHEN l.country IS NOT NULL
         AND fc.first_seen_seq < l.seq
        THEN 1 ELSE 0
    END AS known_country,

    CASE
        WHEN l.device_type IS NOT NULL
         AND fd.first_seen_seq < l.seq
        THEN 1 ELSE 0
    END AS known_device,

    CASE
        WHEN l.browser_family IS NOT NULL
         AND fb.first_seen_seq < l.seq
        THEN 1 ELSE 0
    END AS known_browser,

    CASE
        WHEN l.os_family IS NOT NULL
         AND fo.first_seen_seq < l.seq
        THEN 1 ELSE 0
    END AS known_os

FROM login_history l

LEFT JOIN first_country fc
    ON l.user_id = fc.user_id
   AND l.country = fc.country

LEFT JOIN first_device fd
    ON l.user_id = fd.user_id
   AND l.device_type = fd.device_type

LEFT JOIN first_browser fb
    ON l.user_id = fb.user_id
   AND l.browser_family = fb.browser_family

LEFT JOIN first_os fo
    ON l.user_id = fo.user_id
   AND l.os_family = fo.os_family
""")

print("Step 5: Generating anomaly labels...", flush=True)

con.execute("""
CREATE OR REPLACE TABLE final_features AS

WITH scored AS (

    SELECT
        *,

        (
    CASE
        WHEN country IS NOT NULL
        THEN 1 - known_country
        ELSE 0
    END
    +
    CASE
        WHEN device_type IS NOT NULL
        THEN 1 - known_device
        ELSE 0
    END
    +
    CASE
        WHEN browser_family IS NOT NULL
        THEN 1 - known_browser
        ELSE 0
    END
    +
    CASE
        WHEN os_family IS NOT NULL
        THEN 1 - known_os
        ELSE 0
    END
) AS novelty_score
    FROM behavioral_features
)

SELECT
    *,

    CASE
        WHEN previous_login_count < 3 THEN NULL
        WHEN novelty_score >= 2 THEN 1
        ELSE 0
    END AS behavior_label

FROM scored
""")

print("Step 6: Checking generated labels...", flush=True)

distribution = con.execute("""
SELECT
    COUNT(*) AS total_records,

    COUNT(*) FILTER (
        WHERE behavior_label = 0
    ) AS normal_records,

    COUNT(*) FILTER (
        WHERE behavior_label = 1
    ) AS anomalous_records,

    COUNT(*) FILTER (
        WHERE behavior_label IS NULL
    ) AS insufficient_history

FROM final_features
""").fetchdf()

print(distribution.to_string(index=False))

print("\nStep 7: Exporting Parquet file...", flush=True)

con.execute(f"""
COPY final_features
TO '{parquet_path}'
(FORMAT PARQUET, COMPRESSION ZSTD)
""")

print(f"\nParquet saved to: {PARQUET_PATH}")

con.close()