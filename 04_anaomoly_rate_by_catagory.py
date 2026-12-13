import duckdb
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import pycountry

def country_name(code):
    if code == "Missing":
        return "Missing"

    country = pycountry.countries.get(alpha_2=code.upper())

    if country:
        return country.name

    return code

PARQUET_PATH = "data/processed/rba_historical_features.parquet"
OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(exist_ok=True)

con = duckdb.connect()

MIN_RECORDS = {
    "device_type": 1000,
    "browser_family": 1000,
    "os_family": 1000,
    "country": 10000
}

MAX_CATEGORIES = {
    "device_type": 20,
    "browser_family": 20,
    "os_family": 20,
    "country": 20
}

categories = [
    "device_type",
    "browser_family",
    "os_family",
    "country"
]

all_results = []

for column in categories:

    query = f"""
        SELECT
            COALESCE(CAST({column} AS VARCHAR), 'Missing') AS category,

            COUNT(*) AS total_logins,

            SUM(
                CASE WHEN behavior_label = 1
                THEN 1 ELSE 0 END
            ) AS anomalous_logins,

            SUM(
                CASE WHEN behavior_label = 0
                THEN 1 ELSE 0 END
            ) AS normal_logins,

            100.0 * SUM(
                CASE WHEN behavior_label = 1
                THEN 1 ELSE 0 END
            ) / COUNT(*) AS anomaly_rate

        FROM read_parquet('{PARQUET_PATH}')

        WHERE behavior_label IN (0, 1)

        GROUP BY category

        HAVING COUNT(*) >= {MIN_RECORDS[column]}

        ORDER BY anomaly_rate DESC
    """

    df = con.execute(query).df()

    if df.empty:
        print("No categories met the minimum record requirement.")
        continue

    df = df.head(MAX_CATEGORIES[column])

    df["attribute"] =  column
    all_results.append(df)

    df = df.sort_values("anomaly_rate", ascending=True)

    plt.figure(figsize=(11, max(5, len(df) * 0.4)))

    if column == "country":
            df["category"] = df["category"].apply(country_name)

    bars = plt.barh(
        df["category"],
        df["anomaly_rate"]
    )

    plt.xlabel("Anomaly Rate (%)")
    plt.ylabel(column)
    plt.xlim(0, max(df["anomaly_rate"]) * 1.15)

    for bar, rate in zip(
        bars,
        df["anomaly_rate"],
    ):
        plt.text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}%",
            va="center",
            fontsize=8
        )

    plt.tight_layout()

    filename = f"anomaly_rate_{column}.png"
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {OUTPUT_DIR / filename}")

print("\nAnalysis complete!")

con.close()
