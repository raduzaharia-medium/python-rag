from sentence_transformers import SentenceTransformer
import chromadb
import os

# Load the embedding model
print("Loading embedding model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# Create a collection (like a table in a regular database)
collection = client.get_or_create_collection(name="documents")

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