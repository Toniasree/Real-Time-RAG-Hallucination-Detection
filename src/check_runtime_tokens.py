
import os
os.environ["USE_TF"] = "0"

from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128

context = (
    "It contains knowledge, questions, answers, and hallucination labels. "
    "Explainable Artificial Intelligence helps researchers understand "
    "model predictions. SHAP (SHapley Additive exPlanations) estimates "
    "the contribution of individual features to a model prediction."
)

question = "What is SHAP in explainable AI?"

answer = (
    "SHAP (SHapley Additive exPlanations) estimates the contribution "
    "of individual features to a model prediction."
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

formatted_text = (
    f"Knowledge: {context}\n"
    f"Question: {question}\n"
    f"Answer: {answer}"
)

full_ids = tokenizer(
    formatted_text,
    add_special_tokens=True,
    truncation=False
)["input_ids"]

runtime_ids = tokenizer(
    formatted_text,
    max_length=MAX_LENGTH,
    padding="max_length",
    truncation=True
)["input_ids"]

answer_ids = tokenizer(
    answer,
    add_special_tokens=False
)["input_ids"]

def contains_sequence(sequence, target):

    for i in range(len(sequence) - len(target) + 1):

        if sequence[i:i + len(target)] == target:
            return True

    return False


actual_ids = runtime_ids[:MAX_LENGTH]

if actual_ids and actual_ids[-1] == tokenizer.sep_token_id:
    actual_ids = actual_ids[:-1]

print("========== TOKEN SEQUENCE VERIFICATION ==========")

print("Original tokens:", len(full_ids))
print("Runtime tokens:", len(runtime_ids))
print("Maximum length:", MAX_LENGTH)

print(
    "Truncation:",
    len(full_ids) > MAX_LENGTH
)

print(
    "Complete answer token sequence retained:",
    contains_sequence(actual_ids, answer_ids)
)

print(
    "Question token sequence retained:",
    contains_sequence(
        actual_ids,
        tokenizer(
            question,
            add_special_tokens=False
        )["input_ids"]
    )
)

print("\nToken verification completed!")
