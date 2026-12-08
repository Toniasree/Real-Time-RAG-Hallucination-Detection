
import os
os.environ["USE_TF"] = "0"

import io
import json
import re
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
import torch
import torch.nn as nn

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)


# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Real-Time RAG Hallucination Detection",
    page_icon="🔍",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent.parent

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DISTILBERT_MODEL = "distilbert-base-uncased"
LLM_MODEL = "google/flan-t5-small"

INDEX_PATH = BASE_DIR / "models" / "rag_faiss.index"
METADATA_PATH = BASE_DIR / "models" / "rag_metadata.json"
CNN_PATH = BASE_DIR / "models" / "distilbert_cnn.pth"

SHAP_DIR = BASE_DIR / "results" / "distilbert_cnn_shap"
SHAP_SUMMARY_PATH = SHAP_DIR / "shap_explanation_summary.json"

MAX_LENGTH = 128
RETRIEVAL_THRESHOLD = 0.20
DEVICE = torch.device("cpu")


# ==================================================
# DISTILBERT + 1D-CNN ARCHITECTURE
# ==================================================

class DistilBertCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=768,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv1d(
            in_channels=64,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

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
# LOAD ALL MODELS
# ==================================================

@st.cache_resource
def load_all_models():

    required_files = [
        INDEX_PATH,
        METADATA_PATH,
        CNN_PATH
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing_files:

        raise FileNotFoundError(
            "Required project files are missing: "
            + ", ".join(missing_files)
        )

    with st.spinner("Loading AI models. Please wait..."):

        embedding_model = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu"
        )

        index = faiss.read_index(str(INDEX_PATH))

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        if index.ntotal != len(metadata):

            raise ValueError(
                f"FAISS index has {index.ntotal} vectors "
                f"but metadata has {len(metadata)} chunks."
            )

        llm_tokenizer = AutoTokenizer.from_pretrained(
            LLM_MODEL
        )

        llm_model = AutoModelForSeq2SeqLM.from_pretrained(
            LLM_MODEL
        )

        llm_model.eval()

        distil_tokenizer = AutoTokenizer.from_pretrained(
            DISTILBERT_MODEL
        )

        distil_model = AutoModel.from_pretrained(
            DISTILBERT_MODEL
        )

        distil_model.eval()

        cnn_model = DistilBertCNN().to(DEVICE)

        checkpoint = torch.load(
            CNN_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        cnn_model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        cnn_model.eval()

    return {
        "embedding_model": embedding_model,
        "index": index,
        "metadata": metadata,
        "llm_tokenizer": llm_tokenizer,
        "llm_model": llm_model,
        "distil_tokenizer": distil_tokenizer,
        "distil_model": distil_model,
        "cnn_model": cnn_model
    }


# ==================================================
# PDF AND TXT TEXT EXTRACTION
# ==================================================

def extract_uploaded_text(uploaded_file):

    filename = uploaded_file.name
    extension = Path(filename).suffix.lower()

    if extension == ".txt":

        text = uploaded_file.getvalue().decode(
            "utf-8-sig",
            errors="ignore"
        )

    elif extension == ".pdf":

        pdf_file = io.BytesIO(
            uploaded_file.getvalue()
        )

        reader = PdfReader(pdf_file)

        pages = []

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                pages.append(page_text)

        text = "\n".join(pages)

    else:

        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    if not text.strip():

        raise ValueError(
            f"No readable text found in {filename}. "
            "Scanned PDFs may require OCR."
        )

    return text


# ==================================================
# DOCUMENT CHUNKING
# ==================================================

def split_into_sentences(text):

    paragraphs = re.split(
        r"\n\s*\n",
        text
    )

    sentences = []

    for paragraph in paragraphs:

        paragraph = re.sub(
            r"\s+",
            " ",
            paragraph
        ).strip()

        if not paragraph:
            continue

        parts = re.split(
            r"(?<=[.!?])\s+",
            paragraph
        )

        for sentence in parts:

            sentence = sentence.strip()

            if sentence:
                sentences.append(sentence)

    return sentences


def create_uploaded_chunks(text, filename):

    sentences = split_into_sentences(text)

    chunks = []

    sentences_per_chunk = 3
    overlap = 1

    step = sentences_per_chunk - overlap

    for start in range(
        0,
        len(sentences),
        step
    ):

        selected = sentences[
            start:start + sentences_per_chunk
        ]

        if not selected:
            continue

        chunk_text = " ".join(selected).strip()

        if chunk_text:

            chunks.append({
                "source": filename,
                "text": chunk_text
            })

    return chunks


# ==================================================
# BUILD SEPARATE FAISS INDEX FOR UPLOADS
# ==================================================

def build_uploaded_knowledge_base(
    uploaded_files,
    models
):

    all_chunks = []
    processed_documents = []

    for uploaded_file in uploaded_files:

        text = extract_uploaded_text(uploaded_file)

        chunks = create_uploaded_chunks(
            text,
            uploaded_file.name
        )

        if chunks:

            all_chunks.extend(chunks)

            processed_documents.append(
                uploaded_file.name
            )

    if not all_chunks:

        raise ValueError(
            "No usable text chunks were created "
            "from the uploaded documents."
        )

    texts = [
        item["text"]
        for item in all_chunks
    ]

    with st.spinner(
        "Generating embeddings and building uploaded FAISS index..."
    ):

        embeddings = models["embedding_model"].encode(
            texts,
            batch_size=16,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        uploaded_index = faiss.IndexFlatIP(
            embeddings.shape[1]
        )

        uploaded_index.add(embeddings)

    return (
        uploaded_index,
        all_chunks,
        processed_documents
    )


# ==================================================
# DOCUMENT RETRIEVAL
# ==================================================

def retrieve_context(
    question,
    models,
    top_k=3,
    index=None,
    metadata=None
):

    if index is None:
        index = models["index"]

    if metadata is None:
        metadata = models["metadata"]

    query_embedding = models["embedding_model"].encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    query_embedding = query_embedding.astype(
        "float32"
    )

    actual_k = min(
        top_k,
        index.ntotal
    )

    if actual_k <= 0:
        return []

    scores, indices = index.search(
        query_embedding,
        actual_k
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx == -1:
            continue

        chunk = metadata[int(idx)]

        results.append({
            "text": chunk["text"],
            "source": chunk.get(
                "source",
                "Unknown"
            ),
            "similarity": float(score)
        })

    return results


# ==================================================
# FLAN-T5 ANSWER GENERATION
# ==================================================

def generate_answer(
    context,
    question,
    models
):

    prompt = f"""Answer the question using only the information in the context.
Give a short and direct answer.
Do not use unrelated information.
If the answer is not available in the context, say:
Information not found in the provided document.

Context:
{context}

Question:
{question}

Answer:
"""

    inputs = models["llm_tokenizer"](
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    with torch.no_grad():

        output = models["llm_model"].generate(
            **inputs,
            max_new_tokens=80,
            num_beams=2
        )

    answer = models["llm_tokenizer"].decode(
        output[0],
        skip_special_tokens=True
    )

    return answer


# ==================================================
# HALLUCINATION PREDICTION
# ==================================================

def predict_hallucination(
    context,
    question,
    answer,
    models
):

    combined_text = (
        f"Knowledge: {context}\n"
        f"Question: {question}\n"
        f"Answer: {answer}"
    )

    inputs = models["distil_tokenizer"](
        combined_text,
        return_tensors="pt",
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True
    )

    with torch.no_grad():

        outputs = models["distil_model"](
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        embeddings = outputs.last_hidden_state

        logits = models["cnn_model"](
            embeddings,
            inputs["attention_mask"]
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

        prediction = torch.argmax(
            probabilities
        ).item()

    return (
        prediction,
        probabilities.cpu().tolist()
    )


# ==================================================
# PRECOMPUTED DISTILBERT-CNN SHAP DISPLAY
# ==================================================

def display_distilbert_shap():

    st.header("8. Explainable AI - SHAP Analysis")

    st.write(
        "SHAP (SHapley Additive exPlanations) is used "
        "to study the contribution of model input "
        "representations to hallucination predictions."
    )

    st.info(
        "The following are precomputed explanations "
        "for two selected held-out HaluEval test examples. "
        "They are not explanations of the current live query."
    )

    if not SHAP_SUMMARY_PATH.exists():

        st.warning(
            "SHAP summary file was not found. "
            "Run the DistilBERT-CNN SHAP explanation script first."
        )

        return

    try:

        with open(
            SHAP_SUMMARY_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            summary = json.load(file)

        st.subheader("SHAP Methodology")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Explainer",
                summary.get("Explainer", "N/A")
            )

        with col2:
            st.metric(
                "Background Samples",
                summary.get("Background Samples", "N/A")
            )

        with col3:
            st.metric(
                "SHAP Samples",
                summary.get("SHAP Samples", "N/A")
            )

        st.caption(
            f"Model: {summary.get('Model', 'DistilBERT + 1D-CNN')} | "
            f"Explained output: "
            f"{summary.get('Explained Output', 'Hallucination probability')}"
        )

        examples = summary.get(
            "Explained Test Examples",
            []
        )

        if not examples:

            st.warning(
                "No explained test examples are available."
            )

            return

        st.subheader("Selected Test Example Explanations")

        columns = st.columns(
            min(len(examples), 2)
        )

        for i, example in enumerate(examples):

            with columns[i % len(columns)]:

                test_index = example.get(
                    "Test Index",
                    "N/A"
                )

                actual_label = example.get(
                    "Actual Label",
                    "N/A"
                )

                predicted_label = example.get(
                    "Predicted Label",
                    "N/A"
                )

                actual_text = (
                    "Hallucinated"
                    if actual_label == 1
                    else "Non-Hallucinated"
                )

                predicted_text = (
                    "Hallucinated"
                    if predicted_label == 1
                    else "Non-Hallucinated"
                )

                st.markdown(
                    f"**Test Example {test_index}**"
                )

                st.write(
                    f"Actual Class: {actual_text}"
                )

                st.write(
                    f"Predicted Class: {predicted_text}"
                )

                st.metric(
                    "Non-Hallucination Probability",
                    f"{example.get('Non-Hallucination Probability', 0) * 100:.2f}%"
                )

                st.metric(
                    "Hallucination Probability",
                    f"{example.get('Hallucination Probability', 0) * 100:.2f}%"
                )

                image_name = example.get(
                    "Visualization",
                    ""
                )

                image_path = SHAP_DIR / image_name

                if image_name and image_path.is_file():

                    st.image(
                        str(image_path),
                        caption=(
                            f"SHAP token-position importance "
                            f"for test example {test_index}"
                        ),
                        use_container_width=True
                    )

                else:

                    st.warning(
                        f"Visualization not found: {image_name}"
                    )

        st.subheader("Interpretation")

        st.write(
            summary.get(
                "Interpretation",
                "SHAP values explain model input contributions."
            )
        )

        st.warning(
            "These explanations operate at the embedding level. "
            "Importance is aggregated across 768 embedding dimensions "
            "for each of 128 token positions. They are not direct "
            "word-level explanations."
        )

        st.caption(
            "SHAP results shown here are limited to the selected "
            "test examples and should not be interpreted as "
            "a complete explanation of the entire test dataset."
        )

    except Exception as error:

        st.error(
            f"Unable to display SHAP results: {error}"
        )


# ==================================================
# STREAMLIT APPLICATION
# ==================================================

st.title("Real-Time RAG Hallucination Detection")

st.subheader(
    "MiniLM + FAISS + FLAN-T5 + DistilBERT + 1D-CNN"
)

st.write(
    "An end-to-end Retrieval-Augmented Generation research "
    "prototype that retrieves relevant documents, generates "
    "an answer, and estimates hallucination risk."
)

st.info(
    "Upload your own PDF or TXT documents, or use the "
    "original project knowledge base. The system retrieves "
    "relevant information, generates an answer, and estimates "
    "hallucination risk using the trained classifier."
)


# ==================================================
# MODEL LOADING
# ==================================================

try:

    models = load_all_models()

    st.success(
        "All AI models loaded successfully!"
    )

    st.caption(
        "Embedding: MiniLM | Retrieval: FAISS | "
        "Generator: FLAN-T5-small | "
        "Classifier: DistilBERT + 1D-CNN"
    )

except Exception as error:

    st.error(
        f"Model loading failed: {error}"
    )

    st.stop()


# ==================================================
# SESSION STATE
# ==================================================

if "uploaded_index" not in st.session_state:
    st.session_state["uploaded_index"] = None

if "uploaded_metadata" not in st.session_state:
    st.session_state["uploaded_metadata"] = None

if "uploaded_documents" not in st.session_state:
    st.session_state["uploaded_documents"] = []

if "use_uploaded_docs" not in st.session_state:
    st.session_state["use_uploaded_docs"] = False


st.divider()


# ==================================================
# DOCUMENT UPLOAD SECTION
# ==================================================

st.header("1. Upload Your Documents")

st.write(
    "Upload PDF or TXT files to create a separate "
    "temporary knowledge base."
)

uploaded_files = st.file_uploader(
    "Choose PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if st.button(
    "Index Uploaded Documents",
    type="primary"
):

    if not uploaded_files:

        st.warning(
            "Please upload at least one PDF or TXT file."
        )

    else:

        try:

            (
                new_index,
                new_metadata,
                document_names
            ) = build_uploaded_knowledge_base(
                uploaded_files,
                models
            )

            st.session_state["uploaded_index"] = new_index

            st.session_state["uploaded_metadata"] = new_metadata

            st.session_state["uploaded_documents"] = document_names

            st.session_state["use_uploaded_docs"] = True

            st.success(
                f"Successfully indexed {len(document_names)} "
                f"document(s) and {len(new_metadata)} chunks!"
            )

        except Exception as error:

            st.error(
                f"Document indexing failed: {error}"
            )


# ==================================================
# KNOWLEDGE BASE SELECTION
# ==================================================

st.header("2. Select Knowledge Base")

if st.session_state["uploaded_index"] is not None:

    st.success(
        "Uploaded knowledge base is ready."
    )

    st.write("Indexed documents:")

    for filename in st.session_state["uploaded_documents"]:
        st.write(f"- {filename}")

    st.caption(
        f"Total uploaded chunks: "
        f"{len(st.session_state['uploaded_metadata'])}"
    )

    if st.button(
        "Use Original Project Knowledge Base"
    ):

        st.session_state["use_uploaded_docs"] = False

    if st.button(
        "Use Uploaded Knowledge Base"
    ):

        st.session_state["use_uploaded_docs"] = True

else:

    st.info(
        "Using the original project knowledge base. "
        "Upload and index documents to use your own files."
    )


if st.session_state["use_uploaded_docs"]:

    active_index = st.session_state["uploaded_index"]

    active_metadata = st.session_state["uploaded_metadata"]

    st.success(
        "Active knowledge base: Uploaded documents"
    )

else:

    active_index = models["index"]

    active_metadata = models["metadata"]

    st.info(
        "Active knowledge base: Original project documents"
    )


st.divider()


# ==================================================
# USER QUESTION
# ==================================================

st.header("3. Ask a Question")

question = st.text_area(
    "Enter Your Question",
    height=100,
    placeholder="Example: What is SHAP in explainable AI?"
)


# ==================================================
# RUN RAG PIPELINE
# ==================================================

if st.button(
    "Run RAG Hallucination Detection",
    type="primary"
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        try:

            # ----------------------------------
            # 1. DOCUMENT RETRIEVAL
            # ----------------------------------

            st.header("4. Document Retrieval")

            with st.spinner(
                "Searching relevant documents..."
            ):

                results = retrieve_context(
                    question,
                    models,
                    top_k=3,
                    index=active_index,
                    metadata=active_metadata
                )

            if not results:

                st.warning(
                    "No documents found in the knowledge base."
                )

                st.stop()

            for number, item in enumerate(
                results,
                start=1
            ):

                with st.expander(
                    f"Retrieved Document {number}: {item['source']}"
                ):

                    st.write(item["text"])

                    st.metric(
                        "Similarity Score",
                        f"{item['similarity']:.4f}"
                    )

            best_score = results[0]["similarity"]

            st.write(
                f"Best retrieval similarity: {best_score:.4f}"
            )

            # ----------------------------------
            # 2. RETRIEVAL THRESHOLD
            # ----------------------------------

            if best_score < RETRIEVAL_THRESHOLD:

                st.warning(
                    "Information not found in the provided documents."
                )

                st.info(
                    "Answer generation skipped because the "
                    "retrieval similarity is below the "
                    "configured threshold."
                )

                st.stop()

            # ----------------------------------
            # 3. ANSWER GENERATION
            # ----------------------------------

            st.header("5. FLAN-T5 Answer Generation")

            context = results[0]["text"]

            with st.spinner(
                "Generating answer..."
            ):

                answer = generate_answer(
                    context,
                    question,
                    models
                )

            st.success("Generated Answer")

            st.write(answer)

            # ----------------------------------
            # 4. HALLUCINATION CLASSIFICATION
            # ----------------------------------

            st.header(
                "6. DistilBERT + 1D-CNN Analysis"
            )

            with st.spinner(
                "Analysing hallucination risk..."
            ):

                prediction, probabilities = predict_hallucination(
                    context,
                    question,
                    answer,
                    models
                )

            non_hallucinated_probability = probabilities[0] * 100

            hallucinated_probability = probabilities[1] * 100

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Non-Hallucinated Probability",
                    f"{non_hallucinated_probability:.2f}%"
                )

            with col2:

                st.metric(
                    "Hallucination Probability",
                    f"{hallucinated_probability:.2f}%"
                )

            # ----------------------------------
            # 5. FINAL PREDICTION
            # ----------------------------------

            st.header("7. Final Prediction")

            if prediction == 1:

                st.error(
                    "Potential Hallucination Detected"
                )

                st.write(
                    "The classifier estimates a higher "
                    "hallucination risk for this answer."
                )

            else:

                st.success(
                    "Non-Hallucinated Prediction"
                )

                st.write(
                    "The classifier estimates a lower "
                    "hallucination risk for this answer."
                )

            st.warning(
                "This classifier provides a learned risk estimate, "
                "not a guarantee of factual correctness. "
                "Predictions may contain false positives and "
                "false negatives."
            )

        except Exception as error:

            st.error(
                f"Pipeline execution failed: {error}"
            )


# ==================================================
# EXPLAINABLE AI SECTION
# ==================================================

st.divider()

display_distilbert_shap()


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Research Prototype | HaluEval Dataset | "
    "MiniLM + FAISS + FLAN-T5 + DistilBERT + 1D-CNN"
)

st.caption(
    "SHAP GradientExplainer is used for embedding-level "
    "interpretation of selected DistilBERT + 1D-CNN test examples. "
    "Random Forest baseline SHAP analysis is also part of the study."
)

st.caption(
    "Uploaded document indexes are temporary and "
    "remain available only during the current app session. "
    "The original project FAISS index is not modified."
)
