
import os
os.environ["USE_TF"] = "0"

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-small"

print("Loading FLAN-T5 tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading FLAN-T5 model...")

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.eval()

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

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer


if __name__ == "__main__":

    context = """
    Retrieval-Augmented Generation (RAG) combines information
    retrieval with language generation. It retrieves relevant
    information from external documents and provides that
    information as context to a language model.
    """

    question = "What is Retrieval-Augmented Generation?"

    print("\nQuestion:", question)

    answer = generate_answer(context, question)

    print("\n========== GENERATED ANSWER ==========")
    print(answer)

    print("\nLLM generation test completed!")
