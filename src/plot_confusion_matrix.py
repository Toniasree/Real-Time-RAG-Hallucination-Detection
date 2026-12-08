
import pandas as pd
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

test_data = pd.read_parquet(
    BASE_DIR / "features" / "test_features.parquet"
)

X_test = test_data.drop(columns=["label"])
y_test = test_data["label"]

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

scaler = joblib.load(BASE_DIR / "models" / "cnn_scaler.joblib")

X_scaled = scaler.transform(X_test)

model = HallucinationCNN()

model.load_state_dict(
    torch.load(
        BASE_DIR / "models" / "hallucination_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

X_tensor = torch.tensor(
    X_scaled,
    dtype=torch.float32
).unsqueeze(1)

with torch.no_grad():
    outputs = model(X_tensor)
    predictions = torch.argmax(outputs, dim=1).numpy()

cm = confusion_matrix(y_test, predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Hallucinated", "Hallucinated"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Confusion Matrix - 1D-CNN")
plt.xticks(rotation=15)
plt.tight_layout()

output_path = BASE_DIR / "results" / "cnn_confusion_matrix.png"

plt.savefig(output_path, dpi=300)
plt.close()

print("1D-CNN confusion matrix:")
print(cm)
print("Graph saved at:", output_path)
print("CNN confusion matrix completed!")

