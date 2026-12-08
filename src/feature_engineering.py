from pathlib import Path
import re
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data"
FEATURE_DIR = BASE_DIR / "features"
FEATURE_DIR.mkdir(exist_ok=True)

def extract_features(text):
    parts = re.split(r"\n(?=Question: |Answer: )", str(text), maxsplit=2)

    knowledge = parts[0].replace("Knowledge: ", "", 1) if len(parts) > 0 else ""
    question = parts[1].replace("Question: ", "", 1) if len(parts) > 1 else ""
    answer = parts[2].replace("Answer: ", "", 1) if len(parts) > 2 else ""

    def word_count(value):
        return len(value.split())

    def sentence_count(value):
        return len(re.findall(r"[.!?]+", value))

    def digit_count(value):
        return sum(char.isdigit() for char in value)

    features = {
        "knowledge_word_count": word_count(knowledge),
        "question_word_count": word_count(question),
        "answer_word_count": word_count(answer),
        "knowledge_char_count": len(knowledge),
        "question_char_count": len(question),
        "answer_char_count": len(answer),
        "answer_sentence_count": sentence_count(answer),
        "answer_digit_count": digit_count(answer),
        "answer_question_word_overlap": len(
            set(answer.lower().split()) & set(question.lower().split())
        ),
        "answer_knowledge_word_overlap": len(
            set(answer.lower().split()) & set(knowledge.lower().split())
        ),
    }

    return features

for split in ["train", "test"]:
    input_file = DATA_DIR / f"{split}_ready.parquet"
    df = pd.read_parquet(input_file)

    feature_df = pd.DataFrame(
        [extract_features(text) for text in df["model_input"]]
    )

    feature_df["label"] = df["label"].values

    output_file = FEATURE_DIR / f"{split}_features.parquet"
    feature_df.to_parquet(output_file, index=False)

    print(f"\n{split.upper()} FEATURES CREATED")
    print("Shape:", feature_df.shape)
    print("Saved:", output_file)

print("\nFEATURE ENGINEERING COMPLETED!")
