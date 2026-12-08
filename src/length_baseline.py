
import pandas as pd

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

# Use ONLY answer word count
X_train = train[["answer_word_count"]]
y_train = train["label"]

X_test = test[["answer_word_count"]]
y_test = test["label"]

model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n========== ANSWER-LENGTH-ONLY BASELINE ==========")

print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("Precision:", round(precision_score(y_test, predictions) * 100, 2), "%")
print("Recall:", round(recall_score(y_test, predictions) * 100, 2), "%")
print("F1 Score:", round(f1_score(y_test, predictions) * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\n========== COMPLETED ==========")

