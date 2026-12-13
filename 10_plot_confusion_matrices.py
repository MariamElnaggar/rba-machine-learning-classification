
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_FILE = PROJECT_ROOT / "models" / "model_evaluation_results.json"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("Loading model evaluation results...")

with open(RESULTS_FILE, "r") as file:
    results = json.load(file)

for model_name, model_data in results.items():
    cm = np.array(model_data["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(8, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Anomalous"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format=",",
        colorbar=True
    )

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("Actual Label", fontsize=12)

    plt.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("&", "and")
    )

    output_file = FIGURE_DIR / f"confusion_matrix_{filename}.png"

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    tn, fp, fn, tp = cm.ravel()

    print(f"\n{model_name}")
    print("-" * 45)
    print(f"True Negatives:  {tn:,}")
    print(f"False Positives: {fp:,}")
    print(f"False Negatives: {fn:,}")
    print(f"True Positives:  {tp:,}")
    print(f"Saved: {output_file}")


print("\nAll confusion matrices generated!")