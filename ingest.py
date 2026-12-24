from modules.chunking import load_chunks
from modules.store import collection, embed_documents

# Read all documents from the docs folder and split them into chunks
chunks, metadata = load_chunks("./docs")

print(f"Found {len(chunks)} chunks across all documents")

# Create embeddings
print("Creating embeddings...")
embeddings = embed_documents(chunks, metadata)

# Store in ChromaDB, replacing whatever an earlier run stored
old_ids = collection.get()["ids"]
if old_ids:
    collection.delete(ids=old_ids)
collection.add(
    documents=chunks,
    embeddings=embeddings,
    metadatas=metadata,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print("Ingestion complete. Vector database ready.")