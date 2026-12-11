
from sentence_transformers import SentenceTransformer

# Load a pre-trained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Our sample sentence
sentence = "I love Python programming"

# Convert sentence into numbers
vector = model.encode(sentence)

print("Original sentence:")
print(sentence)

print("\nGenerated embedding:")
print(vector)

print("\nNumber of values:", len(vector))
