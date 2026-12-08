
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

FILE = (
    BASE_DIR / "results" /
    "distilbert_cnn_individual_predictions.csv"
)

df = pd.read_csv(FILE)

groups = ["0-3", "4-6", "7-10", "11-15",
          "16-25", "26-50", "51+"]

results = []

for group in groups:

    subset = df[df["length_group"] == group]

    if len(subset) == 0:
        continue

    y_true = subset["actual"]
    y_pred = subset["predicted"]

    results.append({
        "Answer Length": group,
        "Samples": len(subset),
        "Accuracy": accuracy_score(y_true, y_pred) * 100,
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ) * 100,
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ) * 100,
        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ) * 100
    })

result_df = pd.DataFrame(results)

print("\n========== CNN PERFORMANCE BY ANSWER LENGTH ==========\n")
print(result_df.round(2).to_string(index=False))

output = BASE_DIR / "results" / "cnn_length_group_metrics.csv"

result_df.to_csv(output, index=False)

print("\nSaved:", output)
