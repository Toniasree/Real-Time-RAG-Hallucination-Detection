
import os
import json
import gc

os.environ["USE_TF"] = "0"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import shap
import matplotlib.pyplot as plt

# ---------------- CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_DIR = os.path.join(BASE_DIR, "features")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

SHAP_DIR = os.path.join(RESULT_DIR, "distilbert_cnn_shap")
os.makedirs(SHAP_DIR, exist_ok=True)

DEVICE = torch.device("cpu")

torch.set_num_threads(2)
np.random.seed(42)

BACKGROUND_SIZE = 4
NSAMPLES = 20

# ---------------- MODEL ARCHITECTURE ----------------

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


# ---------------- LOAD TRAINED MODEL ----------------

print("Loading trained DistilBERT + 1D-CNN model...")

model = DistilBERT_CNN().to(DEVICE)

checkpoint = torch.load(
    os.path.join(MODEL_DIR, "distilbert_cnn.pth"),
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully.")

# ---------------- LOAD EMBEDDINGS ----------------

print("\nLoading embedding files...")

train_embeddings = np.load(
    os.path.join(FEATURE_DIR, "distilbert_train_embeddings.npy"),
    mmap_mode="r"
)

test_embeddings = np.load(
    os.path.join(FEATURE_DIR, "distilbert_test_embeddings.npy"),
    mmap_mode="r"
)

test_masks = np.load(
    os.path.join(FEATURE_DIR, "distilbert_test_attention_masks.npy"),
    mmap_mode="r"
)

test_labels = np.load(
    os.path.join(FEATURE_DIR, "distilbert_test_labels.npy")
)

print("Training embeddings:", train_embeddings.shape)
print("Test embeddings:", test_embeddings.shape)

# ---------------- BACKGROUND DATA ----------------

print("\nPreparing SHAP background samples...")

rng = np.random.default_rng(42)

background_indices = rng.choice(
    len(train_embeddings),
    size=BACKGROUND_SIZE,
    replace=False
)

background = np.array(
    train_embeddings[background_indices],
    dtype=np.float32
)

background_tensor = torch.from_numpy(background).to(DEVICE)

print("Background samples:", len(background_tensor))

# ---------------- PREDICTION WRAPPER ----------------

class SHAPPredictor(nn.Module):

    def __init__(self, trained_model, fixed_mask):
        super().__init__()

        self.trained_model = trained_model
        self.fixed_mask = fixed_mask

    def forward(self, embeddings):

        mask = self.fixed_mask.expand(
            embeddings.shape[0], -1
        )

        logits = self.trained_model(embeddings, mask)

        probabilities = torch.softmax(logits, dim=1)

        # Explain hallucination probability (class 1)
        return probabilities[:, 1:2]


# ---------------- SELECT TEST SAMPLES ----------------

print("\nSelecting test examples...")

selected_indices = []

for label in [0, 1]:

    candidates = np.where(test_labels == label)[0]

    if len(candidates) == 0:
        raise RuntimeError(f"No test examples for label {label}")

    selected_indices.append(int(candidates[0]))

print("Selected test indices:", selected_indices)

# ---------------- SHAP EXPLANATION ----------------

all_records = []
summary_results = []

for sample_number, test_index in enumerate(selected_indices, 1):

    print(f"\n========== SHAP SAMPLE {sample_number} ==========")

    sample = np.array(
        test_embeddings[test_index:test_index + 1],
        dtype=np.float32
    )

    sample_mask = np.array(
        test_masks[test_index:test_index + 1],
        dtype=np.float32
    )

    sample_tensor = torch.from_numpy(sample).to(DEVICE)

    mask_tensor = torch.from_numpy(sample_mask).to(DEVICE)

    # Original model prediction
    with torch.no_grad():

        logits = model(sample_tensor, mask_tensor)

        probabilities = torch.softmax(logits, dim=1)[0]

        prediction = int(torch.argmax(probabilities).item())

    true_label = int(test_labels[test_index])

    print("Test index:", test_index)
    print("Actual label:", true_label)
    print("Predicted label:", prediction)
    print("Non-hallucination probability:", round(float(probabilities[0]), 4))
    print("Hallucination probability:", round(float(probabilities[1]), 4))

    # Explain model's hallucination probability
    predictor = SHAPPredictor(model, mask_tensor)
    predictor.eval()

    print("Creating GradientExplainer...")

    explainer = shap.GradientExplainer(
        predictor,
        background_tensor
    )

    print("Calculating SHAP values...")

    shap_values = explainer.shap_values(
        sample_tensor,
        nsamples=NSAMPLES
    )

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 4 and shap_values.shape[-1] == 1:
        shap_values = shap_values[..., 0]

    if shap_values.ndim != 3:
        raise RuntimeError(
            f"Unexpected SHAP output shape: {shap_values.shape}"
        )

    sample_shap = shap_values[0]

    print("SHAP shape:", sample_shap.shape)

    # Aggregate embedding attribution into token-position importance
    position_importance = np.mean(
        np.abs(sample_shap),
        axis=1
    )

    active_positions = np.where(sample_mask[0] > 0)[0]

    ranked_positions = sorted(
        active_positions,
        key=lambda position: position_importance[position],
        reverse=True
    )

    # Save individual SHAP values
    np.save(
        os.path.join(
            SHAP_DIR,
            f"shap_values_test_{test_index}.npy"
        ),
        sample_shap
    )

    # Save token-position attribution plot
    top_positions = ranked_positions[:15]

    plot_values = [
        position_importance[position]
        for position in top_positions
    ]

    plt.figure(figsize=(10, 6))

    plt.barh(
        [str(position) for position in top_positions[::-1]],
        plot_values[::-1]
    )

    plt.xlabel("Mean absolute SHAP value")
    plt.ylabel("Token position")
    plt.title(
        f"DistilBERT-CNN SHAP Token-Position Importance\n"
        f"Test sample {test_index}"
    )

    plt.tight_layout()

    plot_path = os.path.join(
        SHAP_DIR,
        f"shap_position_test_{test_index}.png"
    )

    plt.savefig(plot_path, dpi=200)
    plt.close()

    # Save position-level CSV records
    for position in active_positions:

        all_records.append({
            "Test Index": test_index,
            "Actual Label": true_label,
            "Predicted Label": prediction,
            "Token Position": int(position),
            "Attention Mask": int(sample_mask[0, position]),
            "Mean Absolute SHAP": float(
                position_importance[position]
            )
        })

    summary_results.append({
        "Test Index": test_index,
        "Actual Label": true_label,
        "Predicted Label": prediction,
        "Non-Hallucination Probability": float(probabilities[0]),
        "Hallucination Probability": float(probabilities[1]),
        "SHAP Values Shape": list(sample_shap.shape),
        "Visualization": os.path.basename(plot_path)
    })

    print("Saved visualization:", plot_path)

    del explainer, predictor, sample_tensor
    gc.collect()


# ---------------- SAVE RESULTS ----------------

print("\nSaving SHAP results...")

pd.DataFrame(all_records).to_csv(
    os.path.join(SHAP_DIR, "shap_token_position_importance.csv"),
    index=False
)

with open(
    os.path.join(SHAP_DIR, "shap_explanation_summary.json"),
    "w"
) as file:

    json.dump({
        "Model": "DistilBERT + 1D-CNN",
        "Explainer": "SHAP GradientExplainer",
        "Explained Output": "Hallucination probability (class 1)",
        "Background Dataset": "Training embeddings",
        "Background Samples": BACKGROUND_SIZE,
        "SHAP Samples": NSAMPLES,
        "Explained Test Examples": summary_results,
        "Interpretation": (
            "SHAP values explain embedding-level contributions. "
            "Token-position importance is aggregated across 768 "
            "embedding dimensions. These are not direct word-level "
            "explanations."
        )
    }, file, indent=4)

print("\n========== SHAP EXPLANATION COMPLETED ==========")

print("Output directory:", SHAP_DIR)
print("Explained examples:", len(summary_results))
print("CSV and JSON summaries saved.")
