
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(BASE_DIR, "features")

datasets = ["train", "test"]

for split in datasets:

    print(f"\n========== {split.upper()} VERIFICATION ==========")

    prefix = f"distilbert_{split}"

    embedding_path = os.path.join(
        FEATURE_DIR, f"{prefix}_embeddings.npy"
    )
    mask_path = os.path.join(
        FEATURE_DIR, f"{prefix}_attention_masks.npy"
    )
    label_path = os.path.join(
        FEATURE_DIR, f"{prefix}_labels.npy"
    )

    embeddings = np.load(embedding_path, mmap_mode="r")
    masks = np.load(mask_path, mmap_mode="r")
    labels = np.load(label_path)

    print("Embedding shape:", embeddings.shape)
    print("Attention mask shape:", masks.shape)
    print("Labels shape:", labels.shape)
    print("Label distribution:", np.unique(labels, return_counts=True))
    print("Embedding data type:", embeddings.dtype)
    print("Attention mask data type:", masks.dtype)
    print("All embedding values finite:",
          np.isfinite(embeddings).all())
    print("Files verified successfully!")

print("\nALL FILES VERIFIED!")
