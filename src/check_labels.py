
import pandas as pd
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_parquet(BASE_DIR / "data" / "train_ready.parquet")

for label in [0, 1]:
    print("\n" + "=" * 60)
    print("LABEL:", label)
    print("=" * 60)

    samples = df[df["label"] == label].sample(
        n=3, random_state=42
    )

    for index, row in samples.iterrows():
        text = str(row["model_input"])

        print("\n--- Sample ---")
        print(text[:1200])


