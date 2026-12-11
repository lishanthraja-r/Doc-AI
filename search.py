
import chromadb
from sentence_transformers import SentenceTransformer

# Load our embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to our saved database
client = chromadb.PersistentClient(path="./chroma_db")

# Open our document collection
collection = client.get_collection("docai_documents")

print("Welcome to DocAI Search!")

# Get a question from the user
question = input("\nAsk a question about your PDF: ")

# Convert the question into a vector
question_vector = model.encode(question).tolist()

# Search for the 3 most relevant chunks
results = collection.query(
    query_embeddings=[question_vector],
    n_results=3
)

# Display the retrieved information
print("\nRelevant information from your PDF:\n")

for i, document in enumerate(results["documents"][0], start=1):
    print(f"\n--- Result {i} ---")
    print(document)

print("\nSearch completed!")
