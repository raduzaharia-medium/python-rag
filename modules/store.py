"""The embedding model and vector collection shared by ingest.py and query.py."""

import chromadb

from modules.loading import load_embedder

# Both scripts must use the same embedding model, or search results are meaningless
embedder = load_embedder()

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="documents")
