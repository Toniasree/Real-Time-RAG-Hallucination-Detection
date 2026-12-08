
import pandas as pd
import joblib

from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

train = pd.read_parquet(
    BASE_DIR / "features" / "train_features.parquet"
)

test = pd.read_parquet(
    BASE_DIR / "features" / "test_features.parquet"
)

# Match label counts at every exact answer word count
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

print("\n========== LENGTH-MATCHED TEST DATA ==========")
print("Original test samples:", len(test))
print("Matched test samples:", len(matched_test))
print("\nMatched label distribution:")
print(matched_test["label"].value_counts().sort_index())

print("\nMatched word-count distribution:")
print(
    matched_test.groupby("answer_word_count")["label"]
    .value_counts()
    .unstack(fill_value=0)
)

y_test = matched_test["label"]

# Experiment 1: Existing Random Forest
X_test_all = matched_test.drop(columns=["label"])
X_test_all = X_test_all[train.drop(columns=["label"]).columns]

rf_model = joblib.load(
    BASE_DIR / "models" / "random_forest.joblib"
)

rf_predictions = rf_model.predict(X_test_all)

# Experiment 2: Answer-length-only baseline
length_model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

length_model.fit(
    train[["answer_word_count"]],
    train["label"]
)

length_predictions = length_model.predict(
    matched_test[["answer_word_count"]]
)

def evaluate(name, predictions):
    print("\n", name)
    print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
    print("Precision:", round(precision_score(y_test, predictions, zero_division=0) * 100, 2), "%")
    print("Recall:", round(recall_score(y_test, predictions, zero_division=0) * 100, 2), "%")
    print("F1:", round(f1_score(y_test, predictions, zero_division=0) * 100, 2), "%")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

evaluate("Random Forest - All 10 Features", rf_predictions)
evaluate("Answer Length Only", length_predictions)

print("\n========== EVALUATION COMPLETED ==========")

output = BASE_DIR / "results" / "length_matched_test.csv"
matched_test.to_csv(output, index=False)

print("Matched test data saved to:", output)

