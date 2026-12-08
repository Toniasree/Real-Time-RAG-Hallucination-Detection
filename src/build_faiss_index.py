
import os
os.environ["USE_TF"] = "0"

import json
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = PROJECT_DIR / "results" / "document_chunks.json"
INDEX_FILE = PROJECT_DIR / "models" / "rag_faiss.index"
METADATA_FILE = PROJECT_DIR / "models" / "rag_metadata.json"

print("Loading document chunks...")

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

if not chunks:
    raise ValueError("No chunks found. Run chunk_documents.py first.")

texts = [chunk["text"] for chunk in chunks]

print("Loading MiniLM model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("Generating embeddings...")

embeddings = model.encode(
    texts,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

embeddings = np.asarray(embeddings, dtype=np.float32)

dimension = embeddings.shape[1]

print("Embedding shape:", embeddings.shape)
print("Embedding dimension:", dimension)

print("Building FAISS index...")

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

faiss.write_index(index, str(INDEX_FILE))

with open(METADATA_FILE, "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4, ensure_ascii=False)

print("\n========== FAISS INDEX SUMMARY ==========")
print("Total vectors:", index.ntotal)
print("Vector dimension:", dimension)
print("Index saved:", INDEX_FILE)
print("Metadata saved:", METADATA_FILE)
print("FAISS database created successfully!")
