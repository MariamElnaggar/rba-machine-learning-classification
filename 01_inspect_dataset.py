import duckdb
from pathlib import Path

DATASET_PATH = Path("./rba-dataset/rba-dataset.csv")

con = duckdb.connect()

print("DATASET SCHEMA:")
schema = con.execute(f"""
    DESCRIBE
    SELECT * FROM read_csv_auto('{DATASET_PATH}', sample_size=10000)
""").fetchdf()

print(schema.to_string(index=False))

print("\nTOTAL RECORDS:")
count = con.execute(f"""
    SELECT COUNT(*)
    FROM read_csv_auto('{DATASET_PATH}')
""").fetchone()[0]

print(f"{count:,} records")

print("\nSAMPLE RECORDS:")
sample = con.execute(f"""
    SELECT *
    FROM read_csv_auto('{DATASET_PATH}')
    LIMIT 5
""").fetchdf()

print(sample.to_string(index=False))

print("\nMISSING VALUES:")
columns = [row[0] for row in schema.values]

for column in columns:
    missing = con.execute(f"""
        SELECT COUNT(*)
        FROM read_csv_auto('{DATASET_PATH}')
        WHERE "{column}" IS NULL
    """).fetchone()[0]

    print(f"{column}: {missing:,}")

print("\nLOGIN ATTEMPT STATUS:")
query = f"""
SELECT
    COUNT(*) AS total_records,

    SUM(CASE WHEN "Is Account Takeover"
        THEN 1 ELSE 0 END) AS takeover_records,

    SUM(CASE WHEN NOT "Is Account Takeover"
        THEN 1 ELSE 0 END) AS normal_records,

    SUM(CASE WHEN "Login Successful"
        THEN 1 ELSE 0 END) AS successful_logins,

    SUM(CASE WHEN "Is Account Takeover"
              AND "Login Successful"
        THEN 1 ELSE 0 END) AS takeover_successful,

    SUM(CASE WHEN "Is Account Takeover"
              AND "Is Attack IP"
        THEN 1 ELSE 0 END) AS takeover_from_attack_ip,

    SUM(CASE WHEN "Is Account Takeover"
              AND NOT "Is Attack IP"
        THEN 1 ELSE 0 END) AS takeover_from_other_ip,

    APPROX_COUNT_DISTINCT("User ID") AS approx_unique_users,

    MIN("Login Timestamp") AS first_login,
    MAX("Login Timestamp") AS last_login,

    SUM(CASE WHEN "Round-Trip Time [ms]" IS NULL
        THEN 1 ELSE 0 END) AS missing_rtt

FROM read_csv_auto('{DATASET_PATH}')
"""

result = con.execute(query).fetchdf()

print(result.T.to_string(header=False))

total = result.iloc[0]["total_records"]
takeovers = result.iloc[0]["takeover_records"]

print(f"\nTakeover percentage: {takeovers / total * 100:.4f}%")
print(f"Normal percentage: {(total - takeovers) / total * 100:.4f}%")

con.close()
