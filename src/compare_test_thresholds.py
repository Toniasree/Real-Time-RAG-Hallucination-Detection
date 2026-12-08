import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(BASE_DIR, "results")

file_path = os.path.join(
    RESULT_DIR,
    "distilbert_cnn_individual_predictions.csv"
)

df = pd.read_csv(file_path)

y_true = df["actual"].to_numpy()
probabilities = df["class_1_probability"].to_numpy()

print("Test samples:", len(df))
print("\nActual class distribution:")
print(pd.Series(y_true).value_counts().sort_index())

results = []

for threshold in [0.50, 0.51]:

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_true, predictions) * 100
    precision = precision_score(
        y_true, predictions, zero_division=0
    ) * 100
    recall = recall_score(
        y_true, predictions, zero_division=0
    ) * 100
    f1 = f1_score(
        y_true, predictions, zero_division=0
    ) * 100

    cm = confusion_matrix(y_true, predictions)

    results.append({
        "Threshold": threshold,
        "Accuracy": round(accuracy, 2),
        "Precision": round(precision, 2),
        "Recall": round(recall, 2),
        "F1": round(f1, 2),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1])
    })

results_df = pd.DataFrame(results)

print("\n========== TEST THRESHOLD COMPARISON ==========")
print(results_df.to_string(index=False))

output_path = os.path.join(
    RESULT_DIR,
    "test_threshold_comparison.csv"
)

results_df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
print("\nTest evaluation completed!")