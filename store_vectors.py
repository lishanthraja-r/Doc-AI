
import re
import numpy as np
import chromadb

# 1. Read the chunks
with open("chunks.txt", "r", encoding="utf-8") as file:
    content = file.read()

chunks = re.split(r"--- CHUNK \d+ ---", content)
chunks = [chunk.strip() for chunk in chunks if chunk.strip()]

# 2. Load the saved embeddings
vectors = np.load("document_embeddings.npy")

# 3. Check whether chunks and vectors match
if len(chunks) != len(vectors):
    raise ValueError("Number of chunks and vectors do not match!")

print("Chunks:", len(chunks))
print("Vectors:", len(vectors))

# 4. Create a local ChromaDB database
client = chromadb.PersistentClient(path="./chroma_db")

# 5. Create a collection
collection = client.get_or_create_collection(
    name="docai_documents",
    metadata={"hnsw:space": "cosine"}
)

# 6. Store chunks and their vectors
ids = [f"chunk-{i}" for i in range(len(chunks))]

collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=vectors.tolist()
)

print("\nAll document chunks stored successfully!")
print("Database records:", collection.count())
