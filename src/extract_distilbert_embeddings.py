
import os
import gc
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

# Project configuration
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 4

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FEATURE_DIR = os.path.join(BASE_DIR, "features")

os.makedirs(FEATURE_DIR, exist_ok=True)

print("Loading DistilBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

device = torch.device("cpu")
model.to(device)

def extract_embeddings(input_file, output_prefix):

    print(f"\nProcessing: {input_file}")

    df = pd.read_parquet(input_file)

    texts = df["model_input"].fillna("").astype(str).tolist()
    labels = df["label"].to_numpy(dtype=np.int64)

    total_samples = len(texts)

    embedding_path = os.path.join(
        FEATURE_DIR, f"{output_prefix}_embeddings.npy"
    )

    mask_path = os.path.join(
        FEATURE_DIR, f"{output_prefix}_attention_masks.npy"
    )

    label_path = os.path.join(
        FEATURE_DIR, f"{output_prefix}_labels.npy"
    )

    # Save embeddings directly to disk to reduce RAM usage
    embeddings = np.lib.format.open_memmap(
        embedding_path,
        mode="w+",
        dtype=np.float16,
        shape=(total_samples, MAX_LENGTH, 768)
    )

    attention_masks = np.lib.format.open_memmap(
        mask_path,
        mode="w+",
        dtype=np.uint8,
        shape=(total_samples, MAX_LENGTH)
    )

    for start in range(0, total_samples, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_samples)
        batch_texts = texts[start:end]

        inputs = tokenizer(
            batch_texts,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = model(**inputs)

        batch_embeddings = outputs.last_hidden_state.cpu().numpy()

        embeddings[start:end] = batch_embeddings.astype(np.float16)
        attention_masks[start:end] = inputs["attention_mask"].numpy()

        if end % 100 == 0 or end == total_samples:
            print(f"Processed {end}/{total_samples} samples")

        del inputs, outputs, batch_embeddings
        if start % 100 == 0:
            gc.collect()

    embeddings.flush()
    attention_masks.flush()

    np.save(label_path, labels)

    del embeddings, attention_masks
    gc.collect()

    print(f"Saved embeddings: {embedding_path}")
    print(f"Saved masks: {mask_path}")
    print(f"Saved labels: {label_path}")
    print("Final shape:", (total_samples, MAX_LENGTH, 768))


if __name__ == "__main__":

    extract_embeddings(
        os.path.join(DATA_DIR, "train_ready.parquet"),
        "distilbert_train"
    )

    extract_embeddings(
        os.path.join(DATA_DIR, "test_ready.parquet"),
        "distilbert_test"
    )

    print("\nALL DISTILBERT EMBEDDINGS EXTRACTED SUCCESSFULLY!")
