
import os
import gc
import copy
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------- CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(BASE_DIR, "features")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 0.0001
PATIENCE = 3
RANDOM_STATE = 42

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.set_num_threads(2)

DEVICE = torch.device("cpu")

# ---------------- LOAD DATA ----------------

print("Loading DistilBERT embeddings...")

X = np.load(
    os.path.join(FEATURE_DIR, "distilbert_train_embeddings.npy"),
    mmap_mode="r"
)

MASK = np.load(
    os.path.join(FEATURE_DIR, "distilbert_train_attention_masks.npy"),
    mmap_mode="r"
)

y = np.load(
    os.path.join(FEATURE_DIR, "distilbert_train_labels.npy")
)

print("Embedding shape:", X.shape)
print("Labels shape:", y.shape)

indices = np.arange(len(y))

train_idx, val_idx = train_test_split(
    indices,
    test_size=0.15,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training samples:", len(train_idx))
print("Validation samples:", len(val_idx))

# ---------------- DATASET ----------------

class EmbeddingDataset(Dataset):

    def __init__(self, embeddings, masks, labels, indices):
        self.embeddings = embeddings
        self.masks = masks
        self.labels = labels
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        actual_index = self.indices[index]

        embedding = np.array(
            self.embeddings[actual_index],
            dtype=np.float32
        )

        mask = np.array(
            self.masks[actual_index],
            dtype=np.float32
        )

        label = int(self.labels[actual_index])

        return (
            torch.from_numpy(embedding),
            torch.from_numpy(mask),
            torch.tensor(label, dtype=torch.long)
        )


train_dataset = EmbeddingDataset(X, MASK, y, train_idx)
val_dataset = EmbeddingDataset(X, MASK, y, val_idx)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ---------------- 1D CNN MODEL ----------------

class DistilBERT_CNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=768,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv1d(
            in_channels=64,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(0.3)

        self.fc1 = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, embeddings, attention_mask):

        # Input: [batch, sequence, 768]
        # Conv1D input: [batch, 768, sequence]

        x = embeddings.transpose(1, 2)

        mask = attention_mask.unsqueeze(1).bool()

        x = self.relu(self.conv1(x))
        x = x * mask.float()

        x = self.relu(self.conv2(x))
        x = x * mask.float()

        # Ignore padded positions during max pooling
        x = x.masked_fill(~mask, -1e4)

        x = torch.max(x, dim=2).values

        x = self.dropout(self.relu(self.fc1(x)))

        return self.fc2(x)


model = DistilBERT_CNN().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# ---------------- VALIDATION FUNCTION ----------------

def evaluate(loader):

    model.eval()

    predictions = []
    actual_labels = []
    total_loss = 0.0

    with torch.no_grad():

        for embeddings, masks, labels in loader:

            embeddings = embeddings.to(DEVICE)
            masks = masks.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(embeddings, masks)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predicted = torch.argmax(outputs, dim=1)

            predictions.extend(predicted.cpu().numpy())
            actual_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(actual_labels, predictions)
    f1 = f1_score(actual_labels, predictions, zero_division=0)

    return total_loss / len(loader), accuracy, f1


# ---------------- TRAINING ----------------

best_f1 = -1.0
best_state = None
patience_counter = 0

print("\n========== DISTILBERT + 1D-CNN TRAINING ==========")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    for batch_number, (embeddings, masks, labels) in enumerate(train_loader):

        embeddings = embeddings.to(DEVICE)
        masks = masks.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(embeddings, masks)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        if (batch_number + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1} | "
                f"Batch {batch_number + 1}/{len(train_loader)}"
            )

    train_loss = running_loss / len(train_loader)

    val_loss, val_accuracy, val_f1 = evaluate(val_loader)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
    print(f"Validation F1: {val_f1 * 100:.2f}%")

    if val_f1 > best_f1:

        best_f1 = val_f1
        best_state = copy.deepcopy(model.state_dict())
        patience_counter = 0

        print("Best model updated!")

    else:

        patience_counter += 1
        print("No improvement:", patience_counter)

    if patience_counter >= PATIENCE:
        print("\nEarly stopping activated.")
        break

    gc.collect()


# ---------------- SAVE BEST MODEL ----------------

if best_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_state)

model_path = os.path.join(
    MODEL_DIR,
    "distilbert_cnn.pth"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "best_validation_f1": best_f1,
        "max_length": 128,
        "hidden_dimension": 768
    },
    model_path
)

print("\nBest model saved:", model_path)

# ---------------- SAVE VALIDATION RESULTS ----------------

val_loss, val_accuracy, val_f1 = evaluate(val_loader)

results = {
    "Model": "DistilBERT + 1D-CNN",
    "Validation Accuracy": round(val_accuracy * 100, 2),
    "Validation F1": round(val_f1 * 100, 2),
    "Best Validation F1": round(best_f1 * 100, 2)
}

with open(
    os.path.join(RESULT_DIR, "distilbert_cnn_validation.json"),
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\n========== TRAINING COMPLETED ==========")
print(results)
print("\nTest dataset has NOT been used for training or validation.")
