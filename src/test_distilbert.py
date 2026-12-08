
import torch
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

model.eval()

text = """
Knowledge: The Earth revolves around the Sun.
Question: How long does Earth take to complete one revolution?
Answer: Approximately 365 days.
"""

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=128
)

with torch.no_grad():
    outputs = model(**inputs)

embeddings = outputs.last_hidden_state

print("\n========== DISTILBERT EMBEDDING TEST ==========")
print("Token input shape:", inputs["input_ids"].shape)
print("Embedding shape:", embeddings.shape)
print("Hidden dimension:", model.config.dim)
print("Embedding generated successfully!")
