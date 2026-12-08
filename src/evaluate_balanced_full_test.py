
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

test = pd.read_parquet(
    BASE_DIR / "features" / "test_features.parquet"
)

feature_columns = [
    "knowledge_word_count",
    "question_word_count",
    "answer_word_count",
    "knowledge_char_count",
    "question_char_count",
    "answer_char_count",
    "answer_sentence_count",
    "answer_digit_count",
    "answer_question_word_overlap",
    "answer_knowledge_word_overlap"
]

X_test = test[feature_columns]
y_test = test["label"]

models = {
    "Balanced Logistic Regression":
        "balanced_logistic_regression.joblib",

    "Balanced Random Forest":
        "balanced_random_forest.joblib"
}

results = []

print("\n========== FULL TEST DATASET EVALUATION ==========")
print("Test samples:", len(test))
print("\nTest label distribution:")
print(y_test.value_counts().sort_index())

for name, filename in models.items():

    model_path = BASE_DIR / "models" / filename
    model = joblib.load(model_path)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print("\nModel:", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

results_df = pd.DataFrame(results)

output_path = (
    BASE_DIR / "results" / "balanced_full_test_results.csv"
)

results_df.to_csv(output_path, index=False)

print("\n========== EVALUATION COMPLETED ==========")
print(results_df.to_string(index=False))
print("\nSaved:", output_path)

