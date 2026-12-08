from pathlib import Path
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
import joblib

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cpu")

train = pd.read_parquet(BASE / "features/train_features.parquet")
test = pd.read_parquet(BASE / "features/test_features.parquet")

X = train.drop(columns="label").values.astype(np.float32)
y = train["label"].values.astype(np.int64)

X_test = test.drop(columns="label").values.astype(np.float32)
y_test = test["label"].values.astype(np.int64)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

def make_loader(features, labels, shuffle=False):
    x_tensor = torch.tensor(features).unsqueeze(1)
    y_tensor = torch.tensor(labels, dtype=torch.long)
    return DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=64,
        shuffle=shuffle
    )

train_loader = make_loader(X_train, y_train, True)
val_loader = make_loader(X_val, y_val)
test_loader = make_loader(X_test, y_test)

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

model = HallucinationCNN().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

best_loss = float("inf")
best_weights = copy.deepcopy(model.state_dict())
patience = 5
wait = 0

print("Starting 1D-CNN training on CPU...")

for epoch in range(30):
    model.train()
    total_loss = 0

    for xb, yb in train_loader:
        optimizer.zero_grad()
        outputs = model(xb)
        loss = criterion(outputs, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    model.eval()
    val_loss = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            val_loss += criterion(model(xb), yb).item()

    val_loss /= len(val_loader)
    print(
        f"Epoch {epoch + 1:02d}/30 | "
        f"Train Loss: {total_loss / len(train_loader):.4f} | "
        f"Validation Loss: {val_loss:.4f}"
    )

    if val_loss < best_loss:
        best_loss = val_loss
        best_weights = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print("Early stopping triggered.")
            break

model.load_state_dict(best_weights)
model.eval()

predictions = []
with torch.no_grad():
    for xb, _ in test_loader:
        predictions.extend(model(xb).argmax(dim=1).numpy())

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)

print("\n1D-CNN TEST RESULTS")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

model_dir = BASE / "models"
model_dir.mkdir(exist_ok=True)

torch.save(best_weights, model_dir / "hallucination_cnn.pth")
joblib.dump(scaler, model_dir / "cnn_scaler.joblib")

print("\nCNN model and scaler saved successfully!")
