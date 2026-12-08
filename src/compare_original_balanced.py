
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
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

train = pd.read_parquet(
    BASE_DIR / "features" / "train_features.parquet"
)

test = pd.read_csv(
    BASE_DIR / "results" / "length_matched_test.csv"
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

# Recreate the balanced training subset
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

balanced_train = pd.concat(
    balanced_parts
).sample(frac=1, random_state=42)

X_test = test[feature_columns]
y_test = test["label"]

training_sets = {
    "Original Training (8000)": train,
    "Length-Balanced Training": balanced_train
}

results = []

for training_name, training_data in training_sets.items():

    X_train = training_data[feature_columns]
    y_train = training_data["label"]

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

    for model_name, model in models.items():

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

        print("\nTraining:", training_name)
        print("Model:", model_name)
        print("Accuracy:", round(accuracy * 100, 2), "%")
        print("Precision:", round(precision * 100, 2), "%")
        print("Recall:", round(recall * 100, 2), "%")
        print("F1:", round(f1 * 100, 2), "%")

        results.append({
            "Training Strategy": training_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        })

results_df = pd.DataFrame(results)

output_path = (
    BASE_DIR / "results" / "original_vs_balanced_comparison.csv"
)

results_df.to_csv(output_path, index=False)

print("\n========== FINAL COMPARISON ==========")
print(results_df.to_string(index=False))
print("\nSaved:", output_path)

