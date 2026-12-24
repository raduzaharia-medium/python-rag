import unittest

import chromadb

from modules.chunking import load_chunks
from modules.generation import split_question
from modules.retrieval import retrieve
from modules.store import embed_documents
from tests.helpers import model_and_tokenizer


def split(question: str) -> list[str]:
    model, tokenizer = model_and_tokenizer()
    return split_question(model, tokenizer, question)


class SplittingTests(unittest.TestCase):
    def test_splits_a_compound_question(self) -> None:
        parts = split("How is quality checked both before release and after it?")
        self.assertEqual(len(parts), 2, parts)
        self.assertIn("before", parts[0])
        self.assertIn("after", parts[1])

    def test_leaves_a_simple_question_alone(self) -> None:
        self.assertEqual(split("What keeps my app running during an outage?"), [])

    def test_parts_only_add_chunks(self) -> None:
        chunks, metadata = load_chunks("./docs")
        collection = chromadb.EphemeralClient().get_or_create_collection(name="split")
        collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            embeddings=embed_documents(chunks, metadata),
            documents=chunks,
            metadatas=metadata,
        )
        question = "What are guardrails?"
        alone = retrieve(collection, question)
        both = retrieve(collection, question, ["What does a load balancer do?"])
        self.assertEqual(both[:3], alone)
        self.assertIn("A load balancer", both[3][0])
