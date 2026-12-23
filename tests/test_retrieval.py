import unittest

import chromadb

from modules.chunking import load_chunks
from modules.store import embedder

# (question, text that must appear in one of the top 3 chunks)
CASES = [
    ("How should I choose my chunk size?", "Chunking strategy"),
    ("What is the difference between ChromaDB and Pinecone?", "Vector databases"),
    ("What are guardrails?", "Guardrails are mechanisms"),
    ("What happens if an LLM provider goes down?", "Model gateways"),
]


class RetrievalTests(unittest.TestCase):
    def test_finds_the_right_chunk(self) -> None:
        # An in-memory database, so the real one is never touched
        chunks, metadata = load_chunks("./docs")
        collection = chromadb.EphemeralClient().get_or_create_collection(name="test")
        collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            embeddings=embedder.encode(chunks).tolist(),
            documents=chunks,
            metadatas=metadata,
        )
        for question, expected in CASES:
            with self.subTest(question=question):
                found = collection.query(
                    query_embeddings=[embedder.encode(question).tolist()],
                    n_results=3,
                )["documents"][0]
                self.assertTrue(any(expected in chunk for chunk in found), found)
