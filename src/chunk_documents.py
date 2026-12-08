
import json
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "results" / "extracted_documents.json"
OUTPUT_FILE = PROJECT_DIR / "results" / "document_chunks.json"

SENTENCES_PER_CHUNK = 3
SENTENCE_OVERLAP = 1


def split_into_sentences(text):

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    sentences = []

    for paragraph in paragraphs:

        paragraph = re.sub(r"\s+", " ", paragraph).strip()

        parts = re.split(r"(?<=[.!?])\s+", paragraph)

        for part in parts:

            part = part.strip()

            if part:
                sentences.append(part)

    return sentences


def split_into_chunks(
    text,
    sentences_per_chunk=SENTENCES_PER_CHUNK,
    overlap=SENTENCE_OVERLAP
):

    sentences = split_into_sentences(text)

    chunks = []

    start = 0
    chunk_id = 0

    while start < len(sentences):

        end = min(
            start + sentences_per_chunk,
            len(sentences)
        )

        chunk_text = " ".join(sentences[start:end])

        if chunk_text.strip():

            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text
            })

            chunk_id += 1

        if end == len(sentences):
            break

        start = end - overlap

    return chunks


def create_chunks():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    all_chunks = []

    for document in documents:

        document_chunks = split_into_chunks(
            document["text"]
        )

        for chunk in document_chunks:

            all_chunks.append({
                "chunk_id": len(all_chunks),
                "source": document["filename"],
                "text": chunk["text"]
            })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            all_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    return all_chunks


if __name__ == "__main__":

    print("========== SENTENCE-BASED CHUNKING ==========")

    chunks = create_chunks()

    print("Total chunks:", len(chunks))
    print("Sentences per chunk:", SENTENCES_PER_CHUNK)
    print("Sentence overlap:", SENTENCE_OVERLAP)

    print("\nChunk distribution:")

    for source in sorted(set(c["source"] for c in chunks)):

        count = sum(
            1 for c in chunks if c["source"] == source
        )

        print(source, ":", count, "chunks")

    print("\nFirst few chunks:")

    for chunk in chunks[:5]:

        print(
            f"\nChunk {chunk['chunk_id']} | {chunk['source']}"
        )

        print(chunk["text"])

    print("\nSentence-based chunking completed!")
