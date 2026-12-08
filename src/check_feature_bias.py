
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load training features
df = pd.read_parquet(
    BASE_DIR / "features" / "train_features.parquet"
)

X = df.drop(columns=["label"])
y = df["label"]

print("\n========== FEATURE ANALYSIS ==========")

print("\nAverage feature values by label:")
print(df.groupby("label")[X.columns.tolist()].mean().round(2).T)

print("\n========== RANDOM FOREST FEATURE IMPORTANCE ==========")

model = joblib.load(
    BASE_DIR / "models" / "random_forest.joblib"
)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance", ascending=False
)

print(importance.to_string(index=False))

print("\n========== FEATURE-LABEL CORRELATION ==========")

correlations = df.corr(numeric_only=True)["label"].drop("label")

print(
    correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    ).round(3)
)

print("\n========== ANALYSIS COMPLETED ==========")

