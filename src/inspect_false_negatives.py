
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

predictions = pd.read_csv(
    BASE_DIR / "results" /
    "distilbert_cnn_individual_predictions.csv"
)

test_data = pd.read_parquet(
    BASE_DIR / "data" / "test_ready.parquet"
)

if len(predictions) != len(test_data):
    raise ValueError("Row counts do not match!")

if not (
    predictions["actual"].to_numpy() ==
    test_data["label"].to_numpy()
).all():
    raise ValueError("Dataset row alignment failed!")

combined = pd.concat(
    [
        predictions.reset_index(drop=True),
        test_data.reset_index(drop=True)
    ],
    axis=1
)

fn = combined[
    (combined["actual"] == 1) &
    (combined["predicted"] == 0)
].copy()

print("\n========== FALSE NEGATIVE ANALYSIS ==========")
print("Total false negatives:", len(fn))

print("\nAnswer length distribution:")
print(fn["answer_word_count"].value_counts().sort_index())

print("\n========== FIRST 20 FALSE NEGATIVES ==========")

for index, row in fn.head(20).iterrows():

    print("\n" + "=" * 65)
    print("Sample index:", index)
    print("Answer length:", row["answer_word_count"])
    print(
        "Hallucination probability:",
        round(row["class_1_probability"], 4)
    )
    print("\n", row["model_input"])

output = (
    BASE_DIR / "results" /
    "false_negatives_with_text.csv"
)

fn.to_csv(output, index=False)

print("\nSaved:", output)
