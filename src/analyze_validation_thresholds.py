
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, "results")

input_path = os.path.join(
    RESULT_DIR,
    "distilbert_cnn_validation_predictions.csv"
)

df = pd.read_csv(input_path)

y_true = df["actual"].to_numpy()
probabilities = df["class_1_probability"].to_numpy()

results = []

for threshold in np.arange(0.10, 0.91, 0.01):

    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "threshold": round(float(threshold), 2),
        "accuracy": accuracy_score(y_true, predictions) * 100,
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ) * 100,
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ) * 100,
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ) * 100
    })

results_df = pd.DataFrame(results)

results_df = results_df.round(2)

output_path = os.path.join(
    RESULT_DIR,
    "distilbert_cnn_threshold_analysis.csv"
)

results_df.to_csv(output_path, index=False)

best_row = results_df.loc[results_df["f1"].idxmax()]

default_row = results_df[
    results_df["threshold"] == 0.50
].iloc[0]

print("\n========== THRESHOLD ANALYSIS ==========")

print("\nDefault threshold (0.50):")
print(default_row.to_string())

print("\nBest validation F1 threshold:")
print(best_row.to_string())

print("\nTop 10 thresholds by F1:")
print(
    results_df.sort_values(
        "f1", ascending=False
    ).head(10).to_string(index=False)
)

print("\nSaved:", output_path)

