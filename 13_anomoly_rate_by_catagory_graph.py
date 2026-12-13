from pathlib import Path

import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import pycountry

def country_name(code):
    if code == "Missing":
        return "Missing"

    country = pycountry.countries.get(alpha_2=code.upper())

    if country:
        return country.name

    return code

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/processed/rba_historical_features.parquet"
FIGURE_DIR = ROOT / "reports/figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

MIN_LOGINS = 1000
TOP_COUNTRIES = 20

con = duckdb.connect()
con.execute("SET memory_limit = '7GB'")
con.execute("SET threads = 2")

attributes = {
    "country": "Country",
    "device_type": "Device Type",
    "browser_family": "Browser",
    "os_family": "Operating System",
}

all_results = []

for column, title in attributes.items():

    print(f"Analyzing {title}...")

    query = f"""
        SELECT
            COALESCE(CAST({column} AS VARCHAR), 'Missing') AS category,

            COUNT(*) AS total_logins,

            SUM(CASE WHEN behavior_label = 0 THEN 1 ELSE 0 END)
                AS normal_logins,

            SUM(CASE WHEN behavior_label = 1 THEN 1 ELSE 0 END)
                AS anomalous_logins,

            ROUND(
                100.0 *
                SUM(CASE WHEN behavior_label = 1 THEN 1 ELSE 0 END)
                / COUNT(*),
                2
            ) AS anomaly_percentage

        FROM read_parquet('{DATA_FILE}')
        WHERE behavior_label IS NOT NULL

        GROUP BY category

        HAVING COUNT(*) >= {MIN_LOGINS}

        ORDER BY total_logins DESC
    """

    df = con.execute(query).df()

    if column == "country":
        df = df.head(TOP_COUNTRIES)
        df["category"] = df["category"].apply(country_name)

    df["normal_percentage"] = (
        100 * df["normal_logins"] / df["total_logins"]
    )

    df["anomalous_percentage"] = (
        100 * df["anomalous_logins"] / df["total_logins"]
    )

    df["attribute"] = title

    all_results.append(df)

    # Save individual category results.
    df.to_csv(
        ROOT / "reports" / f"{column}_distribution.csv",
        index=False,
    )

    df = df.sort_values("anomaly_percentage", ascending=True)

    fig, ax = plt.subplots(figsize=(11, max(5, len(df) * 0.35)))

    ax.barh(
        df["category"],
        df["normal_percentage"],
        label="Normal",
        color="#3984C6",
    )

    ax.barh(
        df["category"],
        df["anomalous_percentage"],
        left=df["normal_percentage"],
        label="Anomalous",
        color="#D9534F",
    )

    # Display anomaly percentage and total volume.
    for i, (_, row) in enumerate(df.iterrows()):
        ax.text(
            101,
            i,
            f"{row['anomaly_percentage']:.1f}% anomalous"
            f" | n={row['total_logins']:,}",
            va="center",
            fontsize=8,
        )

    ax.set_xlim(0, 155)
    ax.set_xlabel("Percentage of eligible logins")
    ax.set_ylabel(title)

    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"{column}_anomaly_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

combined_df = pd.concat(all_results, ignore_index=True)

combined_df.to_csv(
    ROOT / "reports" / "all_attribute_distributions.csv",
    index=False,
)

con.close()

print("\nAnalysis completed.")
print("Graphs saved in reports/figures/")
print("CSV reports saved in reports/")
