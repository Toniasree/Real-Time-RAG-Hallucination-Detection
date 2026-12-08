
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_DIR = os.path.join(BASE_DIR, "features")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

BATCH_SIZE = 8
DEVICE = torch.device("cpu")

torch.set_num_threads(2)


class EmbeddingDataset(Dataset):

    def __init__(self, embeddings, masks, labels):
        self.embeddings = embeddings
        self.masks = masks
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        embedding = np.array(
            self.embeddings[index], dtype=np.float32
        )

        mask = np.array(
            self.masks[index], dtype=np.float32
        )

        return (
            torch.from_numpy(embedding),
            torch.from_numpy(mask),
            torch.tensor(int(self.labels[index]), dtype=torch.long)
        )


class DistilBERT_CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(768, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.fc1 = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, embeddings, attention_mask):

        x = embeddings.transpose(1, 2)
        mask = attention_mask.unsqueeze(1).bool()

        x = self.relu(self.conv1(x))
        x = x * mask.float()

        x = self.relu(self.conv2(x))
        x = x * mask.float()

        x = x.masked_fill(~mask, -1e4)
        x = torch.max(x, dim=2).values

        x = self.dropout(self.relu(self.fc1(x)))

        return self.fc2(x)


print("Loading original test embeddings...")

X_test = np.load(
    os.path.join(FEATURE_DIR, "distilbert_test_embeddings.npy"),
    mmap_mode="r"
)

mask_test = np.load(
    os.path.join(FEATURE_DIR, "distilbert_test_attention_masks.npy"),
    mmap_mode="r"
)

y_test = np.load(
    os.path.join(FEATURE_DIR, "distilbert_test_labels.npy")
)

print("Loading matched test indices...")

indices_df = pd.read_csv(
    os.path.join(RESULT_DIR, "length_matched_test_indices.csv")
)

indices = indices_df["original_test_index"].to_numpy(dtype=int)

# Select exactly the same 206 original test samples
X_matched = X_test[indices]
mask_matched = mask_test[indices]
y_matched = y_test[indices]

print("Matched samples:", len(indices))
print("Label distribution:")
print(pd.Series(y_matched).value_counts().sort_index())

if len(indices) != 206:
    raise ValueError("Expected exactly 206 matched samples.")

if not np.array_equal(
    np.sort(np.unique(y_matched, return_counts=True)[1]),
    np.array([103, 103])
):
    raise ValueError("Matched labels are not balanced at 103 each.")

matched_dataset = EmbeddingDataset(
    X_matched,
    mask_matched,
    y_matched
)

matched_loader = DataLoader(
    matched_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nLoading trained DistilBERT-CNN model...")

model = DistilBERT_CNN().to(DEVICE)

checkpoint = torch.load(
    os.path.join(MODEL_DIR, "distilbert_cnn.pth"),
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

predictions = []

print("\nEvaluating matched test samples...")

with torch.no_grad():

    for embeddings, masks, labels in matched_loader:

        embeddings = embeddings.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(embeddings, masks)
        predicted = torch.argmax(outputs, dim=1)

        predictions.extend(predicted.cpu().numpy())

accuracy = accuracy_score(y_matched, predictions)
precision = precision_score(y_matched, predictions, zero_division=0)
recall = recall_score(y_matched, predictions, zero_division=0)
f1 = f1_score(y_matched, predictions, zero_division=0)

cm = confusion_matrix(y_matched, predictions)

print("\n========== LENGTH-MATCHED DISTILBERT-CNN RESULTS ==========")
print("Samples:", len(y_matched))
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1-score : {f1 * 100:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_matched,
    predictions,
    target_names=["Supported (0)", "Hallucinated (1)"],
    zero_division=0
))

results = pd.DataFrame([{
    "Model": "DistilBERT + 1D-CNN",
    "Samples": len(y_matched),
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Recall": recall * 100,
    "F1-score": f1 * 100
}])

output_path = os.path.join(
    RESULT_DIR,
    "distilbert_cnn_matched_results.csv"
)

results.to_csv(output_path, index=False)

print("\nResults saved:", output_path)
print("\n========== EVALUATION COMPLETED ==========")
