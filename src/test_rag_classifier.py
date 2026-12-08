
import os
os.environ["USE_TF"] = "0"

import json
import faiss
import torch
import torch.nn as nn

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM

# ==================================================
# CONFIGURATION
# ==================================================

DEVICE = torch.device("cpu")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DISTILBERT_MODEL = "distilbert-base-uncased"
LLM_MODEL = "google/flan-t5-small"

INDEX_PATH = "models/rag_faiss.index"
METADATA_PATH = "models/rag_metadata.json"
CNN_PATH = "models/distilbert_cnn.pth"

MAX_LENGTH = 128
RETRIEVAL_THRESHOLD = 0.20


# ==================================================
# DISTILBERT CNN ARCHITECTURE
# ==================================================

class DistilBertCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv1d(768, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 32, kernel_size=3, padding=1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.fc1 = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, embeddings, attention_mask):

        x = embeddings.transpose(1, 2)

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))

        mask = attention_mask.unsqueeze(1).bool()
        x = x.masked_fill(~mask, -1e9)

        x = torch.max(x, dim=2).values

        x = self.dropout(self.relu(self.fc1(x)))

        return self.fc2(x)


# ==================================================
# LOAD MODELS
# ==================================================

print("\n========== LOADING MODELS ==========")

print("\nLoading MiniLM...")
embedding_model = SentenceTransformer(
    EMBEDDING_MODEL,
    device="cpu"
)

print("Loading FAISS...")
index = faiss.read_index(INDEX_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

print("Loading FLAN-T5...")
llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
llm_model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
llm_model.eval()

print("Loading DistilBERT...")
distil_tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_MODEL)
distil_model = AutoModel.from_pretrained(DISTILBERT_MODEL)
distil_model.eval()

print("Loading trained 1D-CNN...")
cnn_model = DistilBertCNN().to(DEVICE)

checkpoint = torch.load(
    CNN_PATH,
    map_location=DEVICE,
    weights_only=True
)

cnn_model.load_state_dict(checkpoint["model_state_dict"])
cnn_model.eval()

print("Best validation F1:", checkpoint["best_validation_f1"])
print("Maximum sequence length:", checkpoint["max_length"])
print("Hidden dimension:", checkpoint["hidden_dimension"])

print("\nAll models loaded successfully!")


# ==================================================
# RAG RETRIEVAL
# ==================================================

def retrieve_context(question, top_k=3):

    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = metadata[idx]

        results.append({
            "text": chunk["text"],
            "source": chunk.get("source", "Unknown"),
            "similarity": float(score)
        })

    return results


# ==================================================
# FLAN-T5 ANSWER GENERATION
# ==================================================

def generate_answer(context, question):

    prompt = f"""
Answer the question using only the provided context.
If the answer is not available in the context, say:
Information not found in the provided document.

Context:
{context}

Question:
{question}

Answer:
"""

    inputs = llm_tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.no_grad():

        outputs = llm_model.generate(
            **inputs,
            max_new_tokens=100,
            num_beams=2,
            do_sample=False
        )

    return llm_tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )


# ==================================================
# DISTILBERT + CNN CLASSIFICATION
# ==================================================

def predict_hallucination(context, question, answer):

    question_tokens = distil_tokenizer(
        "Question: " + question,
        add_special_tokens=False
    )["input_ids"]

    answer_tokens = distil_tokenizer(
        "Answer: " + answer,
        add_special_tokens=False
    )["input_ids"]

    special_tokens = distil_tokenizer.num_special_tokens_to_add(
        pair=False
    )

    available_context_tokens = (
        MAX_LENGTH
        - special_tokens
        - len(question_tokens)
        - len(answer_tokens)
    )

    if available_context_tokens < 0:
        raise ValueError(
            "Question and answer exceed the classifier token limit."
        )

    context_tokens = distil_tokenizer(
        "Knowledge: " + context,
        add_special_tokens=False
    )["input_ids"]

    context_tokens = context_tokens[:available_context_tokens]

    input_ids = (
        context_tokens
        + question_tokens
        + answer_tokens
    )

    input_ids = distil_tokenizer.build_inputs_with_special_tokens(
        input_ids
    )

    attention_mask = [1] * len(input_ids)

    padding_length = MAX_LENGTH - len(input_ids)

    input_ids += (
        [distil_tokenizer.pad_token_id] * padding_length
    )

    attention_mask += [0] * padding_length

    input_ids = torch.tensor(
        [input_ids],
        dtype=torch.long
    )

    attention_mask = torch.tensor(
        [attention_mask],
        dtype=torch.long
    )

    with torch.no_grad():

        outputs = distil_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        embeddings = outputs.last_hidden_state

        logits = cnn_model(
            embeddings,
            attention_mask
        )

        probabilities = torch.softmax(logits, dim=1)[0]

        prediction = torch.argmax(probabilities).item()

    return prediction, probabilities.tolist()


# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    question = "What is the capital of Mars?"

    print("\n========================================")
    print(" REAL-TIME RAG HALLUCINATION DETECTION")
    print("========================================")

    print("\nUSER QUESTION:")
    print(question)

    # Retrieve documents
    print("\n========== DOCUMENT RETRIEVAL ==========")

    results = retrieve_context(question)

    if not results:
        print("No relevant documents found.")
        raise SystemExit

    for i, item in enumerate(results, start=1):

        print(f"\nRetrieved Document {i}")
        print("Source:", item["source"])
        print("Similarity:", round(item["similarity"], 4))

    best_score = max(
        item["similarity"] for item in results
    )

    print("\nBest retrieval similarity:", round(best_score, 4))

    # Retrieval confidence check
    if best_score < RETRIEVAL_THRESHOLD:

        print("\n========== FINAL RESULT ==========")
        print("Information not found in the provided documents.")
        print("Answer generation skipped because retrieval confidence is low.")

        raise SystemExit

    context = "\n".join(
        item["text"] for item in results
    )

    # Generate answer
    print("\n========== FLAN-T5 GENERATION ==========")

    answer = generate_answer(context, question)

    print("\nGenerated Answer:")
    print(answer)

    # Classify answer
    print("\n========== DISTILBERT + 1D-CNN ==========")

    prediction, probabilities = predict_hallucination(
        context,
        question,
        answer
    )

    print("\nPrediction:", prediction)

    print(
        "Class 0 probability:",
        round(probabilities[0] * 100, 2),
        "%"
    )

    print(
        "Class 1 probability:",
        round(probabilities[1] * 100, 2),
        "%"
    )

    # Final result
    print("\n========== FINAL RESULT ==========")

    if prediction == 1:
        print("Potential hallucination detected.")
    else:
        print("No hallucination detected by the classifier.")

    print("\nNote: Classifier output is a risk estimate, not a factual guarantee.")

    print("\nEnd-to-end testing completed!")
