
import json
from pathlib import Path
from pypdf import PdfReader

PROJECT_DIR = Path(__file__).resolve().parent.parent
DOCUMENT_DIR = PROJECT_DIR / "data" / "documents"
OUTPUT_DIR = PROJECT_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_txt(file_path):
    return file_path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(file_path):
    reader = PdfReader(str(file_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return "\n".join(item["text"] for item in pages)


def load_documents():
    documents = []

    for file_path in DOCUMENT_DIR.iterdir():

        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()

        try:
            if suffix == ".txt":
                text = read_txt(file_path)

            elif suffix == ".pdf":
                text = read_pdf(file_path)

            else:
                print(f"Skipped unsupported file: {file_path.name}")
                continue

            if not text.strip():
                print(f"Warning: No text found in {file_path.name}")
                continue

            documents.append({
                "filename": file_path.name,
                "text": text
            })

            print(f"Loaded: {file_path.name}")
            print(f"Characters: {len(text)}")

        except Exception as error:
            print(f"Error reading {file_path.name}: {error}")

    return documents


if __name__ == "__main__":
    print("========== DOCUMENT INGESTION ==========")

    loaded_documents = load_documents()

    output_file = OUTPUT_DIR / "extracted_documents.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(loaded_documents, file, indent=4, ensure_ascii=False)

    print("\n========== SUMMARY ==========")
    print("Documents loaded:", len(loaded_documents))
    print("Output saved:", output_file)

    if loaded_documents:
        print("Document ingestion successful!")
    else:
        print("No documents were loaded.")
