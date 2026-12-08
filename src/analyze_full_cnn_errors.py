
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

PREDICTION_FILE = (
    BASE_DIR / "results" / "distilbert_cnn_test_results.csv"
)

DATA_FILE = BASE_DIR / "data" / "test_ready.parquet"

pred = pd.read_csv(PREDICTION_FILE)
data = pd.read_parquet(DATA_FILE)

print("Prediction columns:", pred.columns.tolist())
print("Dataset shape:", data.shape)
print("Prediction shape:", pred.shape)

print("\nFirst prediction rows:")
print(pred.head().to_string(index=False))

print("\nFirst dataset rows:")
print(data.head().to_string(index=False))

if len(pred) != len(data):
    raise ValueError(
        "Prediction and test dataset row counts do not match."
    )

if not {"label", "model_input"}.issubset(data.columns):
    raise ValueError("Required dataset columns are missing.")

if not {"actual", "predicted"}.issubset(pred.columns):
    raise ValueError(
        "Expected actual and predicted columns were not found. "
        "Check the displayed prediction columns."
    )

if not (pred["actual"].to_numpy() == data["label"].to_numpy()).all():
    raise ValueError(
        "Prediction row order does not match test dataset."
    )

report = pred.copy()

report["answer_word_count"] = [
    len(text.split("Answer:")[-1].strip().split())
    for text in data["model_input"]
]

report["correct"] = (
    report["actual"] == report["predicted"]
)

print("\n========== FULL TEST METRICS ==========")
print("Total samples:", len(report))
print("Correct:", report["correct"].sum())
print("Accuracy:", round(report["correct"].mean() * 100, 2), "%")

print("\n========== CONFUSION COUNTS ==========")
print(
    pd.crosstab(
        report["actual"],
        report["predicted"],
        rownames=["Actual"],
        colnames=["Predicted"]
    )
)

print("\n========== ERROR ANALYSIS BY ANSWER LENGTH ==========")

report["length_group"] = pd.cut(
    report["answer_word_count"],
    bins=[-1, 3, 6, 10, 15, 25, 50, 10000],
    labels=[
        "0-3", "4-6", "7-10", "11-15",
        "16-25", "26-50", "51+"
    ]
)

summary = report.groupby(
    ["length_group", "actual", "predicted"],
    observed=False
).size().unstack(
    ["actual", "predicted"],
    fill_value=0
)

print(summary)

print("\n========== FALSE POSITIVE LENGTHS ==========")

fp = report[
    (report["actual"] == 0) &
    (report["predicted"] == 1)
]

print("False positives:", len(fp))

print(
    fp["answer_word_count"].describe()
)

output = BASE_DIR / "results" / "full_cnn_error_analysis.csv"
report.to_csv(output, index=False)

print("\nSaved:", output)
print("Full test error analysis completed!")
