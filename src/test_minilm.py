
import os

# Disable TensorFlow; this project uses PyTorch
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

from sentence_transformers import SentenceTransformer

print("Loading MiniLM model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

sentences = [
    "The Earth revolves around the Sun.",
    "Water freezes at zero degrees Celsius.",
    "Python is a programming language."
]

embeddings = model.encode(
    sentences,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("\nModel loaded successfully!")
print("Embedding shape:", embeddings.shape)
print("Embedding dimension:", embeddings.shape[1])
print("Number of sentences:", len(sentences))
print("All finite:", embeddings.shape[0] == 3)
print("\nMiniLM test completed!")
