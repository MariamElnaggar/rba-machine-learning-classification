import duckdb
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PARQUET_FILE = PROJECT_ROOT / "data" / "processed" / "rba_features.parquet"

FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()

columns = [
    "browser_family",
    "os_family",
    "device_type",
    "country"
]

for column in columns:

    print(f"\nProcessing {column}...")

    # Retrieve category counts
    query = f"""
        SELECT
            COALESCE(CAST({column} AS VARCHAR), 'Missing') AS category,
            COUNT(*) AS records
        FROM read_parquet('{PARQUET_FILE.as_posix()}')
        GROUP BY {column}
        ORDER BY records DESC
        LIMIT 30
    """

    df = con.execute(query).df()

    if column == "country":
        df = df.head(20)
        df["category"] = df["category"].apply(country_name)

    print(df.to_string(index=False))

    df = df.sort_values("records", ascending=True)

    fig, ax = plt.subplots(figsize=(11, max(5, len(df) * 0.35)))
    bars = ax.barh(
        df["category"],
        df["records"]
    )

    ax.bar_label(
        bars,
        labels=[f"{value:,}" for value in df["records"]],
        padding=4,
        fontsize=9
    )

    ax.set_xlabel("Number of Login Records")
    ax.set_ylabel("Category")

    ax.grid(
        axis="x",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.set_xlim(0, df["records"].max() * 1.18)

    plt.tight_layout()

    output_file = FIGURE_DIR / f"figure_{column}.png"

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

con.close()

print("\nAll authentication category graphs generated!")
