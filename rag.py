
import chromadb
from sentence_transformers import SentenceTransformer
import ollama

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("docai_documents")

print("Welcome to DocAI - AI Document Assistant!")

# Get user question
question = input("\nAsk a question about your PDF: ")

# Convert question into embedding
question_vector = model.encode(question).tolist()

# Retrieve relevant chunks
results = collection.query(
    query_embeddings=[question_vector],
    n_results=3
)

# Prepare context
context = "\n\n".join(results["documents"][0])

# Ask LLM to answer using retrieved context
response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "system",
            "content": "Answer the user's question using only the provided PDF context. If the answer is not present, say you could not find it in the PDF."
        },
        {
            "role": "user",
            "content": f"PDF Context:\n{context}\n\nQuestion: {question}"
        }
    ]
)

print("\nDocAI Answer:")
print(response["message"]["content"])
