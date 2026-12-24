import unittest

import chromadb

from modules.chunking import load_chunks
from modules.generation import context_helps
from modules.retrieval import retrieve
from modules.store import embed_documents
from tests.helpers import model_and_tokenizer
from tests.test_retrieval_hard import CASES

UNRELATED = [
    "What is the capital of France?",
    "How are you today?",
    "How do I bake sourdough bread?",
    "What is 17 times 23?",
    "hello",
]


class RelevanceTests(unittest.TestCase):
    collection: chromadb.Collection

    @classmethod
    def setUpClass(cls) -> None:
        chunks, metadata = load_chunks("./docs")
        client = chromadb.EphemeralClient()
        cls.collection = client.get_or_create_collection(name="relevance")
        cls.collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            embeddings=embed_documents(chunks, metadata),
            documents=chunks,
            metadatas=metadata,
        )

    def test_finds_nothing_for_unrelated_questions(self) -> None:
        for question in UNRELATED:
            with self.subTest(question=question):
                self.assertEqual(retrieve(self.collection, question), [])

    def test_keeps_answerable_questions(self) -> None:
        for question in CASES:
            with self.subTest(question=question):
                self.assertTrue(self.helps(question))

    def test_model_turns_away_missing_details(self) -> None:
        for question in [
            "How much does Pinecone cost per month?",
            "What learning rate should I use with LoRA?",
        ]:
            with self.subTest(question=question):
                self.assertFalse(self.helps(question))

    def helps(self, question: str) -> bool:
        """Both checks query.py makes before answering."""
        chunks = [chunk for chunk, _ in retrieve(self.collection, question)]
        model, tokenizer = model_and_tokenizer()
        return bool(chunks) and context_helps(model, tokenizer, question, chunks)
