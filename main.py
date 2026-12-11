
# Read the extracted document
with open("extracted_text.txt", "r", encoding="utf-8") as file:
    document_text = file.read()

# Decide chunk size and overlap
chunk_size = 500
overlap = 100

# Create an empty list
chunks = []

# Divide the document into chunks
start = 0

while start < len(document_text):

    end = start + chunk_size

    chunk = document_text[start:end]

    chunks.append(chunk)

    start = end - overlap

# Save all chunks into a new file
with open("chunks.txt", "w", encoding="utf-8") as file:

    for number, chunk in enumerate(chunks, start=1):

        file.write(f"\n--- CHUNK {number} ---\n")
        file.write(chunk)
        file.write("\n")

print("Chunking completed successfully!")
print("Total chunks:", len(chunks))
print("Chunks saved in chunks.txt")
