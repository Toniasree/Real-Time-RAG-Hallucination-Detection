
import os
os.environ["USE_TF"] = "0"

import json
import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Model paths
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-small"

INDEX_PATH = "models/rag_faiss.index"
METADATA_PATH = "models/rag_metadata.json"

print("Loading MiniLM...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

print("Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

print("Loading FLAN-T5...")
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
model.eval()

def retrieve_context(question, top_k=3):
    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    question_embedding = question_embedding.astype("float32")

    scores, indices = index.search(question_embedding, top_k)

    retrieved_chunks = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        chunk = metadata[idx]

        retrieved_chunks.append({
            "text": chunk["text"],
            "source": chunk.get("source", "Unknown"),
            "similarity": float(score)
        })

    return retrieved_chunks


def generate_answer(context, question):
    prompt = f"""
Answer the question using only the provided context.
If the answer is not available, say:
Information not found in the provided document.

Context:
{context}

Question:
{question}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            num_beams=2,
            do_sample=False
        )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )


if __name__ == "__main__":

    question = "What is Retrieval-Augmented Generation?"

    print("\n========== USER QUESTION ==========")
    print(question)

    print("\nRetrieving relevant context...")

    results = retrieve_context(question)

    if not results:
        print("No relevant documents found.")
        raise SystemExit

    context = "\n".join(item["text"] for item in results)

    print("\n========== RETRIEVED CONTEXT ==========")

    for i, item in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Source:", item["source"])
        print("Similarity:", round(item["similarity"], 4))
        print("Text:", item["text"][:500])

    print("\nGenerating answer using FLAN-T5...")

    answer = generate_answer(context, question)

    print("\n========== GENERATED ANSWER ==========")
    print(answer)

    print("\nRAG generation test completed!")
