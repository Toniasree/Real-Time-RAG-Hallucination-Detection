
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

df = pd.read_parquet(
    BASE_DIR / "features" / "train_features.parquet"
)

print("\n========== ANSWER LENGTH ANALYSIS ==========")

print("\nAnswer word-count statistics by label:")
print(
    df.groupby("label")["answer_word_count"]
    .agg(["count", "mean", "median", "min", "max"])
)

print("\nSentence-count statistics by label:")
print(
    df.groupby("label")["answer_sentence_count"]
    .agg(["mean", "median", "min", "max"])
)

bins = [-1, 3, 6, 10, 15, 25, 50, 100, float("inf")]
labels = [
    "0-3", "4-6", "7-10", "11-15",
    "16-25", "26-50", "51-100", "100+"
]

df["answer_length_group"] = pd.cut(
    df["answer_word_count"],
    bins=bins,
    labels=labels
)

print("\n========== LABEL DISTRIBUTION BY ANSWER LENGTH ==========")

counts = pd.crosstab(
    df["answer_length_group"],
    df["label"]
)

print("\nSample counts:")
print(counts)

rates = pd.crosstab(
    df["answer_length_group"],
    df["label"],
    normalize="index"
) * 100

print("\nPercentage of each label within answer-length group:")
print(rates.round(2))

print("\n========== ANALYSIS COMPLETED ==========")

