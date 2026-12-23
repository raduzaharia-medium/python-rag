"""The embedding model and vector collection shared by ingest.py and query.py."""

import chromadb
from sentence_transformers import SentenceTransformer

# Both scripts must use the same embedding model, or search results are meaningless
embedder = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="documents")
