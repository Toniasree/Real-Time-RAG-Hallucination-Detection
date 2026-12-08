
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

original = pd.read_csv(
    RESULTS_DIR / "ml_model_comparison.csv"
)

balanced = pd.read_csv(
    RESULTS_DIR / "balanced_full_test_results.csv"
)

# Standardize metric column names
original = original.rename(columns={"F1": "F1-score"})
balanced = balanced.rename(columns={"F1": "F1-score"})

original["Training Strategy"] = "Original Training"
balanced["Training Strategy"] = "Length-Balanced Training"

comparison = pd.concat(
    [original, balanced],
    ignore_index=True
)

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

for column in metrics:
    comparison[column] = comparison[column] * 100

comparison = comparison[
    ["Training Strategy", "Model"] + metrics
]

comparison = comparison.round(2)

print("\n========== CONSOLIDATED MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

output_path = RESULTS_DIR / "final_model_comparison.csv"
comparison.to_csv(output_path, index=False)

print("\nSaved:", output_path)

