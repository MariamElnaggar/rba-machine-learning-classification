
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_FILE = PROJECT_ROOT / "models" / "model_evaluation_results.json"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

print("Loading model evaluation results...")

with open(RESULTS_FILE, "r") as file:
    results = json.load(file)

model_names = []
accuracy = []
precision = []
recall = []
f1_score = []

for model_key, model_data in results.items():

    model_names.append(model_data.get("model_name", model_key))

    accuracy.append(model_data["accuracy"])
    precision.append(model_data["precision"])
    recall.append(model_data["recall"])
    f1_score.append(model_data["f1_score"])

print("\nClassification Performance")
print("---------------------------")

for i, model in enumerate(model_names):
    print(f"\n{model}")
    print(f"Accuracy:  {accuracy[i]:.4f}")
    print(f"Precision: {precision[i]:.4f}")
    print(f"Recall:    {recall[i]:.4f}")
    print(f"F1-score:  {f1_score[i]:.4f}")

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1_score
}

x = np.arange(len(model_names))
width = 0.18

plt.figure(figsize=(12, 7))

for i, (metric_name, values) in enumerate(metrics.items()):

    offset = (i - 1.5) * width

    bars = plt.bar(
        x + offset,
        values,
        width,
        label=metric_name
    )

    plt.bar_label(
        bars,
        labels=[f"{value:.3f}" for value in values],
        padding=2,
        fontsize=8
    )


plt.xticks(x, model_names, rotation=10)
plt.ylabel("Score")
plt.xlabel("Classification Model")

plt.ylim(0, 1.12)
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

output_file = FIGURE_DIR / "figure_5_classification_performance.png"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nGraph generated successfully:")
print(output_file)