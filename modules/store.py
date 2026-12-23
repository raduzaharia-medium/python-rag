"""The embedding model and vector collection shared by ingest.py and query.py."""

import chromadb

from modules.loading import load_embedder

# Both scripts must use the same embedding model, or search results are meaningless
embedder = load_embedder()


def embed_documents(texts: list[str]) -> list[list[float]]:
    # EmbeddingGemma expects a different prefix for documents and for questions
    return embedder.encode(texts, prompt_name="Document").tolist()


def embed_query(question: str) -> list[float]:
    return embedder.encode(question, prompt_name="SearchQuery").tolist()


client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="documents")
