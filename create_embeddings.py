
import re
import numpy as np
from sentence_transformers import SentenceTransformer

# Read all the chunks
with open("chunks.txt", "r", encoding="utf-8") as file:
    content = file.read()

# Separate the chunks
chunks = re.split(r"--- CHUNK \d+ ---", content)

# Remove empty chunks
chunks = [chunk.strip() for chunk in chunks if chunk.strip()]

print("Total chunks found:", len(chunks))

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert all chunks into vectors
vectors = model.encode(chunks, show_progress_bar=True)

# Save the vectors
np.save("document_embeddings.npy", vectors)

print("\nEmbeddings created successfully!")
print("Total vectors:", len(vectors))
print("Values per vector:", vectors.shape[1])
print("Saved as document_embeddings.npy")
