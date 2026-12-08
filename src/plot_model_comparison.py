import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

csv_path = BASE_DIR / "results" / "ml_model_comparison.csv"
output_path = BASE_DIR / "results" / "model_comparison.png"

df = pd.read_csv(csv_path)

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

df_plot = df.set_index("Model")[metrics] * 100

ax = df_plot.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.75
)

plt.title("Performance Comparison of Hallucination Detection Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("Performance (%)")
plt.ylim(90, 100)
plt.xticks(rotation=0)
plt.legend(title="Evaluation Metrics")
plt.grid(axis="y", linestyle="--", alpha=0.5)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=8)

plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.close()

print("Model comparison graph created successfully!")
print("Saved at:", output_path)
