
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

prediction_file = (
    BASE_DIR / "results" /
    "distilbert_cnn_individual_predictions.csv"
)

test_file = BASE_DIR / "data" / "test_ready.parquet"

predictions = pd.read_csv(prediction_file)
test_data = pd.read_parquet(test_file)

print("Prediction rows:", len(predictions))
print("Test dataset rows:", len(test_data))

# Verify row alignment before combining
if len(predictions) != len(test_data):
    raise ValueError("Row counts do not match!")

if not (predictions["actual"].to_numpy() ==
        test_data["label"].to_numpy()).all():
    raise ValueError(
        "Labels do not match row by row. "
        "Cannot safely combine these files."
    )

# Combine prediction details with original text
combined = pd.concat(
    [
        predictions.reset_index(drop=True),
        test_data.reset_index(drop=True)
    ],
    axis=1
)

# Extract short-answer false positives
fp = combined[
    (combined["actual"] == 0) &
    (combined["predicted"] == 1) &
    (combined["answer_word_count"] <= 3)
].copy()

print("\n========== SHORT ANSWER FALSE POSITIVE TEXT ==========")
print("Total false positives:", len(fp))

for index, row in fp.head(20).iterrows():

    print("\n" + "=" * 70)
    print("Sample index:", index)
    print("Hallucination probability:",
          round(row["class_1_probability"], 4))

    print("\nORIGINAL MODEL INPUT:")
    print(row["model_input"])

# Save all false-positive examples with original text
output = (
    BASE_DIR / "results" /
    "short_answer_false_positives_with_text.csv"
)

fp.to_csv(output, index=False)

print("\nSaved:", output)
