
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_parquet(
    BASE_DIR / "features" / "test_features.parquet"
)

bins = [-1, 3, 6, 10, 15, 25, 50, 100, float("inf")]

labels = [
    "0-3", "4-6", "7-10", "11-15",
    "16-25", "26-50", "51-100", "100+"
]

df["length_group"] = pd.cut(
    df["answer_word_count"],
    bins=bins,
    labels=labels
)

print("\n========== TEST DATASET LENGTH DISTRIBUTION ==========")

print("\nSample counts by answer length:")
print(
    pd.crosstab(df["length_group"], df["label"])
)

print("\nLabel percentages within each length group:")
print(
    (
        pd.crosstab(
            df["length_group"],
            df["label"],
            normalize="index"
        ) * 100
    ).round(2)
)

print("\n========== TEST DATASET ANALYSIS COMPLETED ==========")

