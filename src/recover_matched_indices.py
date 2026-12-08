
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

test = pd.read_parquet(
    BASE_DIR / "features" / "test_features.parquet"
)

matched_parts = []

for word_count, group in test.groupby("answer_word_count"):
    class_0 = group[group["label"] == 0]
    class_1 = group[group["label"] == 1]

    n = min(len(class_0), len(class_1))

    if n > 0:
        matched_parts.append(
            class_0.sample(n=n, random_state=42)
        )
        matched_parts.append(
            class_1.sample(n=n, random_state=42)
        )

matched_test = pd.concat(matched_parts).sort_index()

output = BASE_DIR / "results" / "length_matched_test_indices.csv"

pd.DataFrame({
    "original_test_index": matched_test.index
}).to_csv(output, index=False)

print("Recovered samples:", len(matched_test))
print("Label distribution:")
print(matched_test["label"].value_counts().sort_index())
print("Saved:", output)

