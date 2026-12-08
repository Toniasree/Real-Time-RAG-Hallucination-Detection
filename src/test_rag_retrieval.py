
import os
os.environ["USE_TF"] = "0"

import json
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__).resolve().parent.parent

INDEX_FILE = PROJECT_DIR / "models" / "rag_faiss.index"
METADATA_FILE = PROJECT_DIR / "models" / "rag_metadata.json"

print("Loading MiniLM model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Loading FAISS index...")

index = faiss.read_index(str(INDEX_FILE))

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)


def retrieve_context(question, top_k=3):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    actual_k = min(top_k, index.ntotal)

    scores, indices = index.search(query_embedding, actual_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "score": float(score),
            "source": chunks[idx]["source"],
            "text": chunks[idx]["text"]
        })

    return results


if __name__ == "__main__":

    question = "What is SHAP in explainable AI?"

    print("\nUser Question:")
    print(question)

    results = retrieve_context(question)

    print("\n========== RETRIEVED CONTEXT ==========")

    for number, result in enumerate(results, start=1):
        print(f"\nResult {number}")
        print("Similarity:", round(result["score"], 4))
        print("Source:", result["source"])
        print("Text:", result["text"])

    print("\nRAG retrieval test completed!")
