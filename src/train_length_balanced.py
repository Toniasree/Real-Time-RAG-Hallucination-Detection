
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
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

test = pd.read_csv(
    BASE_DIR / "results" / "length_matched_test.csv"
)

# Balance training samples within each exact answer word count
balanced_parts = []

for word_count, group in train.groupby("answer_word_count"):
    class_0 = group[group["label"] == 0]
    class_1 = group[group["label"] == 1]

    n = min(len(class_0), len(class_1))

    if n > 0:
        balanced_parts.append(
            class_0.sample(n=n, random_state=42)
        )
        balanced_parts.append(
            class_1.sample(n=n, random_state=42)
        )

balanced_train = pd.concat(balanced_parts).sample(
    frac=1, random_state=42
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

X_train = balanced_train[feature_columns]
y_train = balanced_train["label"]

X_test = test[feature_columns]
y_test = test["label"]

print("\n========== BALANCED TRAINING DATA ==========")
print("Original training samples:", len(train))
print("Balanced training samples:", len(balanced_train))
print("\nBalanced label counts:")
print(y_train.value_counts().sort_index())

print("\n========== TRAINING AND EVALUATION ==========")

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)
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

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

    safe_name = name.lower().replace(" ", "_")
    joblib.dump(
        model,
        BASE_DIR / "models" / f"balanced_{safe_name}.joblib"
    )

results_df = pd.DataFrame(results)

output_path = BASE_DIR / "results" / "balanced_training_comparison.csv"
results_df.to_csv(output_path, index=False)

print("\n========== EXPERIMENT COMPLETED ==========")
print(results_df.to_string(index=False))
print("\nResults saved:", output_path)

