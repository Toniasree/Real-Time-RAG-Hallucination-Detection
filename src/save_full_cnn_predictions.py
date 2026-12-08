
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_DIR = BASE_DIR / "features"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"
DATA_FILE = BASE_DIR / "data" / "test_ready.parquet"

BATCH_SIZE = 8
DEVICE = torch.device("cpu")

os.environ["USE_TF"] = "0"
torch.set_num_threads(2)


class EmbeddingDataset(Dataset):

    def __init__(self, embeddings, masks, labels):
        self.embeddings = embeddings
        self.masks = masks
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            torch.tensor(
                np.array(self.embeddings[index], dtype=np.float32)
            ),
            torch.tensor(
                np.array(self.masks[index], dtype=np.float32)
            ),
            torch.tensor(
                int(self.labels[index]),
                dtype=torch.long
            )
        )


class DistilBERT_CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(768, 64, 3, padding=1)
        self.conv2 = nn.Conv1d(64, 32, 3, padding=1)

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


print("Loading test dataset...")

data = pd.read_parquet(DATA_FILE)

X_test = np.load(
    FEATURE_DIR / "distilbert_test_embeddings.npy",
    mmap_mode="r"
)

mask_test = np.load(
    FEATURE_DIR / "distilbert_test_attention_masks.npy",
    mmap_mode="r"
)

y_test = np.load(
    FEATURE_DIR / "distilbert_test_labels.npy"
)

if not (
    len(data) == len(X_test) == len(mask_test) == len(y_test)
):
    raise ValueError("Test dataset and embeddings row counts differ.")

if not np.array_equal(data["label"].to_numpy(), y_test):
    raise ValueError(
        "Dataset labels and embedding labels do not match."
    )

print("Test samples:", len(data))

dataset = EmbeddingDataset(X_test, mask_test, y_test)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Loading trained CNN...")

model = DistilBERT_CNN().to(DEVICE)

checkpoint = torch.load(
    MODEL_DIR / "distilbert_cnn.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

all_predictions = []
all_probabilities = []

print("\nGenerating individual predictions...")

with torch.no_grad():

    for batch_number, (embeddings, masks, labels) in enumerate(loader):

        embeddings = embeddings.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(embeddings, masks)

        probabilities = torch.softmax(outputs, dim=1)
        predictions = torch.argmax(probabilities, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_probabilities.extend(probabilities.cpu().numpy())

        if (batch_number + 1) % 50 == 0:
            print(
                f"Processed {min((batch_number + 1) * BATCH_SIZE, len(data))}"
                f"/{len(data)}"
            )

all_predictions = np.array(all_predictions)
all_probabilities = np.array(all_probabilities)

report = pd.DataFrame({
    "actual": y_test,
    "predicted": all_predictions,
    "class_0_probability": all_probabilities[:, 0],
    "class_1_probability": all_probabilities[:, 1],
    "answer_word_count": [
        len(text.split("Answer:")[-1].strip().split())
        for text in data["model_input"]
    ]
})

report["correct"] = (
    report["actual"] == report["predicted"]
)

report["error_type"] = "Correct"

report.loc[
    (report["actual"] == 0) & (report["predicted"] == 1),
    "error_type"
] = "False Positive"

report.loc[
    (report["actual"] == 1) & (report["predicted"] == 0),
    "error_type"
] = "False Negative"

accuracy = accuracy_score(
    report["actual"],
    report["predicted"]
)

print("\n========== FULL TEST PREDICTION SUMMARY ==========")
print("Total samples:", len(report))
print("Correct predictions:", report["correct"].sum())
print("Incorrect predictions:", (~report["correct"]).sum())
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nError types:")
print(report["error_type"].value_counts())

print("\n========== ANSWER LENGTH ERROR ANALYSIS ==========")

report["length_group"] = pd.cut(
    report["answer_word_count"],
    bins=[-1, 3, 6, 10, 15, 25, 50, 10000],
    labels=[
        "0-3", "4-6", "7-10", "11-15",
        "16-25", "26-50", "51+"
    ]
)

summary = pd.crosstab(
    report["length_group"],
    report["error_type"]
)

print(summary)

print("\n========== FALSE POSITIVE ANALYSIS ==========")

fp = report[report["error_type"] == "False Positive"]

print("False positives:", len(fp))

if len(fp) > 0:
    print("\nFalse positive answer lengths:")
    print(fp["answer_word_count"].describe())

output_path = RESULT_DIR / "distilbert_cnn_individual_predictions.csv"

report.to_csv(output_path, index=False)

print("\nIndividual predictions saved:", output_path)
print("Analysis completed!")
