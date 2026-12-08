import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FILE = (
    BASE_DIR / "results" /
    "distilbert_cnn_individual_predictions.csv"
)

df = pd.read_csv(FILE)

# Short answers incorrectly classified as hallucinated
fp = df[
    (df["answer_word_count"] <= 3) &
    (df["actual"] == 0) &
    (df["predicted"] == 1)
].copy()

print("\n========== SHORT ANSWER FALSE POSITIVES ==========")
print("Total false positives:", len(fp))

print("\nProbability statistics:")
print(
    fp["class_1_probability"]
    .describe()
    .round(4)
)

print("\n========== 20 FALSE POSITIVE SAMPLES ==========\n")

# Display the 20 highest hallucination probabilities
samples = fp.sort_values(
    "class_1_probability",
    ascending=False
).head(20)

for index, row in samples.iterrows():

    print("-" * 60)
    print("Sample:", index)
    print("Answer length:", row["answer_word_count"])
    print("Actual label:", row["actual"])
    print("Predicted label:", row["predicted"])
    print(
        "Hallucination probability:",
        round(row["class_1_probability"], 4)
    )

output = (
    BASE_DIR / "results" /
    "short_answer_false_positives.csv"
)

fp.to_csv(output, index=False)

print("\nSaved:", output)