
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

# Load the exact same length-matched test samples
test = pd.read_csv(
    BASE_DIR / "results" / "length_matched_test.csv"
)

X_test = test.drop(columns=["label", "answer_length_group"], errors="ignore")
y_test = test["label"]

# Keep the original 10-feature order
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

X_test = X_test[feature_columns]

# Load Logistic Regression and Random Forest
lr_model = joblib.load(
    BASE_DIR / "models" / "logistic_regression.joblib"
)

rf_model = joblib.load(
    BASE_DIR / "models" / "random_forest.joblib"
)

# Define the same CNN architecture used during training
class HallucinationCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)

# Load CNN scaler and model
scaler = joblib.load(
    BASE_DIR / "models" / "cnn_scaler.joblib"
)

cnn = HallucinationCNN()

state_dict = torch.load(
    BASE_DIR / "models" / "hallucination_cnn.pth",
    map_location="cpu",
    weights_only=True
)

cnn.load_state_dict(state_dict)
cnn.eval()

# Generate predictions
lr_predictions = lr_model.predict(X_test)
rf_predictions = rf_model.predict(X_test)

X_scaled = scaler.transform(X_test.values)

X_tensor = torch.tensor(
    X_scaled,
    dtype=torch.float32
).unsqueeze(1)

with torch.no_grad():
    outputs = cnn(X_tensor)
    cnn_predictions = torch.argmax(outputs, dim=1).numpy()

# Evaluate all models on identical samples
models = {
    "Logistic Regression": lr_predictions,
    "Random Forest": rf_predictions,
    "1D-CNN": cnn_predictions
}

results = []

print("\n========== LENGTH-MATCHED MODEL COMPARISON ==========")
print("Test samples:", len(y_test))
print("Label distribution:")
print(y_test.value_counts().sort_index())

for name, predictions in models.items():
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print("\nModel:", name)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

results_df = pd.DataFrame(results)

output_path = BASE_DIR / "results" / "matched_model_comparison.csv"
results_df.to_csv(output_path, index=False)

print("\n========== COMPARISON COMPLETED ==========")
print(results_df.to_string(index=False))
print("\nSaved:", output_path)

