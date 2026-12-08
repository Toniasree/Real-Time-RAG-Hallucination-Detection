
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

train = pd.read_parquet(DATA_DIR / "train_ready.parquet")
test = pd.read_parquet(DATA_DIR / "test_ready.parquet")

print("\n========== DATASET INFORMATION ==========")

print("\nTrain shape:", train.shape)
print("Test shape:", test.shape)

print("\nTrain columns:", train.columns.tolist())
print("Test columns:", test.columns.tolist())

print("\n========== MISSING VALUES ==========")

print("\nTrain missing values:")
print(train.isnull().sum())

print("\nTest missing values:")
print(test.isnull().sum())

print("\n========== LABEL DISTRIBUTION ==========")

print("\nTrain labels:")
print(train["label"].value_counts())

print("\nTest labels:")
print(test["label"].value_counts())

print("\n========== DUPLICATE CHECK ==========")

print("\nTrain duplicate rows:", train.duplicated().sum())
print("Test duplicate rows:", test.duplicated().sum())

train_duplicates = set(train["model_input"].astype(str))
test_duplicates = set(test["model_input"].astype(str))

overlap = train_duplicates.intersection(test_duplicates)

print("\nUnique train inputs:", len(train_duplicates))
print("Unique test inputs:", len(test_duplicates))
print("Train-test overlapping inputs:", len(overlap))

if len(overlap) == 0:
    print("\nNo exact train-test input overlap detected.")
else:
    print("\nWARNING: Exact duplicate inputs found across train and test.")

print("\n========== CHECK COMPLETED ==========")

