
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "test_ready.parquet"

df = pd.read_parquet(DATA_FILE)

samples = pd.concat([
    df[df["label"] == 0].sample(n=5, random_state=42),
    df[df["label"] == 1].sample(n=5, random_state=42)
])

samples = samples.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# These were the two false-positive samples
for sample_number in [4, 6]:

    row = samples.iloc[sample_number - 1]

    print("\n" + "=" * 65)
    print("FALSE POSITIVE SAMPLE:", sample_number)
    print("=" * 65)

    print("\nActual label:", row["label"])
    print("\nComplete original training input:\n")
    print(row["model_input"])

    print(
        "\nAnswer word count:",
        len(row["model_input"].split("Answer:")[-1].split())
    )
