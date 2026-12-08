
import os
import gc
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
    f1_score
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(BASE_DIR, "features")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

RANDOM_STATE = 42
BATCH_SIZE = 8

torch.set_num_threads(2)
DEVICE = torch.device("cpu")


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

        return (
            torch.tensor(
                self.embeddings[actual_index].copy(),
                dtype=torch.float32
            ),
            torch.tensor(
                self.masks[actual_index].copy(),
                dtype=torch.long
            ),
            torch.tensor(
                self.labels[actual_index],
                dtype=torch.long
            )
        )


class DistilBertCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(
            768, 64, kernel_size=3, padding=1
        )
        self.conv2 = nn.Conv1d(
            64, 32, kernel_size=3, padding=1
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, embeddings, attention_mask):
        x = embeddings.transpose(1, 2)

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))

        mask = attention_mask.unsqueeze(1).bool()
        x = x.masked_fill(~mask, -1e9)

        x = torch.max(x, dim=2).values

        x = self.dropout(self.relu(self.fc1(x)))

        return self.fc2(x)


def main():
    print("Loading training embeddings...")

    X = np.load(
        os.path.join(
            FEATURE_DIR,
            "distilbert_train_embeddings.npy"
        ),
        mmap_mode="r"
    )

    MASK = np.load(
        os.path.join(
            FEATURE_DIR,
            "distilbert_train_attention_masks.npy"
        ),
        mmap_mode="r"
    )

    y = np.load(
        os.path.join(
            FEATURE_DIR,
            "distilbert_train_labels.npy"
        )
    )

    print("Embedding shape:", X.shape)
    print("Mask shape:", MASK.shape)
    print("Label shape:", y.shape)

    indices = np.arange(len(y))

    _, val_idx = train_test_split(
        indices,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Recreated validation samples:", len(val_idx))
    print("Validation class distribution:")
    print(pd.Series(y[val_idx]).value_counts().sort_index())

    dataset = EmbeddingDataset(X, MASK, y, val_idx)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    checkpoint_path = os.path.join(
        MODEL_DIR,
        "distilbert_cnn.pth"
    )

    print("\nLoading existing CNN checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = DistilBertCNN().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint best validation F1:",
          checkpoint.get("best_validation_f1"))

    probabilities = []
    actual_labels = []

    print("\nGenerating validation probabilities...")

    with torch.no_grad():
        for batch_X, batch_mask, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_mask = batch_mask.to(DEVICE)

            logits = model(batch_X, batch_mask)

            probs = torch.softmax(logits, dim=1)

            probabilities.extend(
                probs[:, 1].cpu().numpy()
            )

            actual_labels.extend(
                batch_y.numpy()
            )

    probabilities = np.array(probabilities)
    actual_labels = np.array(actual_labels)

    predictions = (probabilities >= 0.5).astype(int)

    print("\n========== VALIDATION RESULTS ==========")

    print("Samples:", len(actual_labels))
    print("Accuracy:",
          round(accuracy_score(actual_labels, predictions) * 100, 2))
    print("Precision:",
          round(precision_score(
              actual_labels, predictions, zero_division=0
          ) * 100, 2))
    print("Recall:",
          round(recall_score(
              actual_labels, predictions, zero_division=0
          ) * 100, 2))
    print("F1:",
          round(f1_score(
              actual_labels, predictions, zero_division=0
          ) * 100, 2))

    output = pd.DataFrame({
        "actual": actual_labels,
        "class_1_probability": probabilities,
        "predicted_at_0_5": predictions
    })

    output_path = os.path.join(
        RESULT_DIR,
        "distilbert_cnn_validation_predictions.csv"
    )

    output.to_csv(output_path, index=False)

    print("\nSaved:", output_path)
    print("\nValidation probability summary:")
    print(pd.Series(probabilities).describe())

    del X, MASK, y, model, dataset, loader
    gc.collect()

    print("\nValidation probability generation completed!")


if __name__ == "__main__":
    main()
