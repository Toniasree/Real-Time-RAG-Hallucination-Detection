
import pandas as pd
import shap
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained Random Forest model
model = joblib.load(BASE_DIR / "models" / "random_forest.joblib")

# Load test features
test_data = pd.read_parquet(
    BASE_DIR / "features" / "test_features.parquet"
)

X_test = test_data.drop(columns=["label"])
X_sample = X_test.sample(n=100, random_state=42)

print("Model loaded successfully!")
print("Test data shape:", X_test.shape)
print("SHAP sample shape:", X_sample.shape)

# Calculate SHAP values
print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# Select hallucination class (label 1)
if isinstance(shap_values, list):
    values = shap_values[1]
elif shap_values.ndim == 3:
    values = shap_values[:, :, 1]
else:
    values = shap_values

# Generate SHAP summary plot
shap.summary_plot(
    values,
    X_sample,
    show=False
)

plt.tight_layout()

# Save graph
output_path = BASE_DIR / "results" / "shap_summary.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print("\nSHAP EXPLAINABILITY COMPLETED!")
print("SHAP graph saved at:", output_path)

