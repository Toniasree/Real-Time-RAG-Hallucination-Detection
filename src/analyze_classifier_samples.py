
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_FILE = BASE_DIR / "results" / "classifier_sample_validation.csv"
DATA_FILE = BASE_DIR / "data" / "test_ready.parquet"

results = pd.read_csv(RESULT_FILE)
data = pd.read_parquet(DATA_FILE)

# Recreate the exact 10-sample selection
samples = pd.concat([
    data[data["label"] == 0].sample(n=5, random_state=42),
    data[data["label"] == 1].sample(n=5, random_state=42)
])

samples = samples.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Verify row alignment
if len(results) != len(samples):
    raise ValueError("Sample count mismatch!")

# Calculate answer word count
answer_lengths = []

for text in samples["model_input"]:
    answer = text.split("Answer:")[-1].strip()
    answer_lengths.append(len(answer.split()))

report = pd.DataFrame({
    "actual": results["actual"],
    "predicted": results["predicted"],
    "answer_word_count": answer_lengths
})

report["correct"] = (
    report["actual"] == report["predicted"]
)

print("\n========== CLASSIFIER SAMPLE ANALYSIS ==========\n")
print(report.to_string(index=True))

print("\n========== PREDICTION SUMMARY ==========\n")
print("Correct:", report["correct"].sum())
print("Incorrect:", (~report["correct"]).sum())

print("\n========== ANSWER LENGTH BY PREDICTION ==========\n")

print(
    report.groupby(["actual", "predicted"])
    ["answer_word_count"]
    .agg(["count", "mean", "min", "max"])
)

output = BASE_DIR / "results" / "classifier_sample_length_analysis.csv"
report.to_csv(output, index=False)

print("\nSaved:", output)
