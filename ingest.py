from modules.chunking import load_chunks
from modules.store import collection, embedder

# Read all documents from the docs folder and split them into chunks
chunks, metadata = load_chunks("./docs")

print(f"Found {len(chunks)} chunks across all documents")

# Create embeddings
print("Creating embeddings...")
embeddings = embedder.encode(chunks).tolist()

# Store in ChromaDB
collection.add(
    documents=chunks,
    embeddings=embeddings,
    metadatas=metadata,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print("Ingestion complete. Vector database ready.")