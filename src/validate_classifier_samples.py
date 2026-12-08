
import os
os.environ["USE_TF"] = "0"

import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from transformers import AutoTokenizer, AutoModel

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "test_ready.parquet"
MODEL_FILE = BASE_DIR / "models" / "distilbert_cnn.pth"

MAX_LENGTH = 128
DEVICE = torch.device("cpu")

MODEL_NAME = "distilbert-base-uncased"


# ==========================================
# CNN ARCHITECTURE
# ==========================================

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


# ==========================================
# LOAD TEST DATA
# ==========================================

print("Loading HaluEval test dataset...")

df = pd.read_parquet(DATA_FILE)

print("Test dataset:", df.shape)
print("Label distribution:")
print(df["label"].value_counts().sort_index())


# Select 5 samples from each class
samples = pd.concat([
    df[df["label"] == 0].sample(
        n=5, random_state=42
    ),
    df[df["label"] == 1].sample(
        n=5, random_state=42
    )
])

samples = samples.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ==========================================
# LOAD MODELS
# ==========================================

print("\nLoading DistilBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("Loading DistilBERT...")

distil_model = AutoModel.from_pretrained(
    MODEL_NAME
).to(DEVICE)

distil_model.eval()

print("Loading trained 1D-CNN...")

cnn_model = DistilBertCNN().to(DEVICE)

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=True
)

cnn_model.load_state_dict(
    checkpoint["model_state_dict"]
)

cnn_model.eval()


# ==========================================
# RUN CLASSIFICATION
# ==========================================

correct = 0
results = []

print("\n========== CLASSIFIER VALIDATION ==========")

for i, row in samples.iterrows():

    text = str(row["model_input"])
    actual = int(row["label"])

    # Exactly the same tokenization as training
    inputs = tokenizer(
        text,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = distil_model(
            input_ids=inputs["input_ids"].to(DEVICE),
            attention_mask=inputs["attention_mask"].to(DEVICE)
        )

        embeddings = outputs.last_hidden_state

        logits = cnn_model(
            embeddings,
            inputs["attention_mask"].to(DEVICE)
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

        predicted = torch.argmax(
            probabilities
        ).item()

    if actual == predicted:
        correct += 1

    results.append({
        "actual": actual,
        "predicted": predicted
    })

    print(f"\nSample {i + 1}")
    print("Actual label:", actual)
    print("Predicted label:", predicted)

    print(
        "Class 0 probability:",
        round(probabilities[0].item() * 100, 2),
        "%"
    )

    print(
        "Class 1 probability:",
        round(probabilities[1].item() * 100, 2),
        "%"
    )

    print("Correct:", actual == predicted)


# ==========================================
# SUMMARY
# ==========================================

print("\n========== VALIDATION SUMMARY ==========")

print("Samples tested:", len(samples))
print("Correct predictions:", correct)

print(
    "Sample accuracy:",
    round(correct / len(samples) * 100, 2),
    "%"
)

print("\nNote: This is a 10-sample diagnostic,")
print("not a replacement for full test-set evaluation.")


# Save diagnostic results
output_file = BASE_DIR / "results" / "classifier_sample_validation.csv"

pd.DataFrame(results).to_csv(
    output_file,
    index=False
)

print("\nResults saved:", output_file)
print("Validation completed!")
