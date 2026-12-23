import os

import chromadb

from modules.store import collection, embedder

# Read all documents from the docs folder
docs_path = "./docs"
chunks: list[str] = []
metadata: list[chromadb.Metadata] = []

for filename in os.listdir(docs_path):
    if filename.endswith(".txt"):
        with open(os.path.join(docs_path, filename), "r") as f:
            text = f.read()
            
        # Split into paragraphs - our chunking strategy
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        
        for i, paragraph in enumerate(paragraphs):
            chunks.append(paragraph)
            metadata.append({"source": filename, "chunk": i})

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