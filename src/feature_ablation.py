
import pandas as pd
import joblib

from pathlib import Path
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

train = pd.read_parquet(BASE_DIR / "features" / "train_features.parquet")
test = pd.read_parquet(BASE_DIR / "features" / "test_features.parquet")

X_train = train.drop(columns=["label"])
y_train = train["label"]

X_test = test.drop(columns=["label"])
y_test = test["label"]

original_model = joblib.load(
    BASE_DIR / "models" / "random_forest.joblib"
)

top_features = [
    "answer_sentence_count",
    "answer_word_count",
    "answer_char_count"
]

experiments = {
    "All 10 features": X_train.columns.tolist(),
    "Top 3 features only": top_features,
    "Remaining 7 features": [
        col for col in X_train.columns
        if col not in top_features
    ]
}

results = []

print("\n========== FEATURE ABLATION EXPERIMENT ==========")

for experiment_name, selected_features in experiments.items():

    model = clone(original_model)

    model.fit(X_train[selected_features], y_train)

    predictions = model.predict(X_test[selected_features])

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    matrix = confusion_matrix(y_test, predictions)

    print("\nExperiment:", experiment_name)
    print("Features used:", len(selected_features))
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")
    print("Confusion Matrix:")
    print(matrix)

    results.append({
        "Experiment": experiment_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

results_df = pd.DataFrame(results)

output_path = BASE_DIR / "results" / "feature_ablation.csv"
results_df.to_csv(output_path, index=False)

print("\n========== EXPERIMENT SUMMARY ==========")
print(results_df.to_string(index=False))
print("\nResults saved to:", output_path)
print("\nFEATURE ABLATION COMPLETED!")

