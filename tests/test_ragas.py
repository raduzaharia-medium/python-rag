"""The four RAGAS metrics, written by hand.

These are simplified versions: retrieval is scored per chunk, and the local
model acts as a yes/no judge for the answers.
"""

import re
import unittest
from functools import cache

import chromadb

from modules.chunking import load_chunks
from modules.generation import complete, generate_answer
from modules.prompts import build_faithfulness_prompt, build_relevancy_prompt
from modules.store import embedder
from tests.helpers import model_and_tokenizer

# question -> text identifying each chunk needed to answer it
CASES: dict[str, list[str]] = {
    "How should I choose my chunk size?": ["Chunking strategy"],
    "What are guardrails?": ["Guardrails are mechanisms"],
    "What is the difference between online and offline evaluation?": [
        "Online evaluation"
    ],
    "How does a RAG pipeline work?": ["A RAG pipeline consists"],
}


def retrieve(question: str) -> list[str]:
    """The top 3 chunks, from an in-memory copy of the documents."""
    chunks, metadata = load_chunks("./docs")
    collection = chromadb.EphemeralClient().get_or_create_collection(name="ragas")
    collection.add(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        embeddings=embedder.encode(chunks).tolist(),
        documents=chunks,
        metadatas=metadata,
    )
    return collection.query(
        query_embeddings=[embedder.encode(question).tolist()], n_results=3
    )["documents"][0]


@cache
def answered(question: str) -> tuple[list[str], str]:
    chunks = retrieve(question)
    model, tokenizer = model_and_tokenizer()
    return chunks, generate_answer(model, tokenizer, question, chunks)


def judge(prompt: str) -> bool:
    model, tokenizer = model_and_tokenizer()
    return complete(model, tokenizer, prompt, max_tokens=5).lower().startswith("yes")


class RagasTests(unittest.TestCase):
    def test_context_precision(self) -> None:
        """Relevant chunks should be ranked first."""
        for question, needed in CASES.items():
            with self.subTest(question=question):
                hits = 0
                precisions: list[float] = []
                for rank, chunk in enumerate(retrieve(question), start=1):
                    if any(text in chunk for text in needed):
                        hits += 1
                        precisions.append(hits / rank)
                score = sum(precisions) / len(precisions) if precisions else 0.0
                print(f"\nprecision {score:.2f}  {question}")
                self.assertGreaterEqual(score, 0.5)

    def test_context_recall(self) -> None:
        """Every needed chunk should be retrieved."""
        for question, needed in CASES.items():
            with self.subTest(question=question):
                chunks = retrieve(question)
                found = sum(any(text in c for c in chunks) for text in needed)
                score = found / len(needed)
                print(f"\nrecall {score:.2f}  {question}")
                self.assertEqual(score, 1.0)

    def test_faithfulness(self) -> None:
        """Sentences in the answer should be supported by the chunks."""
        for question in CASES:
            with self.subTest(question=question):
                chunks, answer = answered(question)
                context = "\n\n".join(chunks)
                claims = [
                    c for c in re.split(r"(?<=[.!?])\s+|\n+", answer) if len(c) > 20
                ]
                supported = [
                    judge(build_faithfulness_prompt(context, c)) for c in claims
                ]
                score = sum(supported) / len(claims) if claims else 0.0
                print(f"\nfaithfulness {score:.2f}  {question}")
                self.assertGreaterEqual(score, 0.8, answer)

    def test_answer_relevancy(self) -> None:
        """The answer should address the question."""
        for question in CASES:
            with self.subTest(question=question):
                answer = answered(question)[1]
                self.assertTrue(judge(build_relevancy_prompt(question, answer)), answer)


class JudgeTests(unittest.TestCase):
    """A judge that always says yes would make the tests above meaningless."""

    def test_rejects_an_unsupported_claim(self) -> None:
        context = "ChromaDB runs locally and is well suited for prototyping."
        claim = "ChromaDB is a paid cloud service run by Google."
        self.assertFalse(judge(build_faithfulness_prompt(context, claim)))

    def test_rejects_an_off_topic_answer(self) -> None:
        question = "What are guardrails?"
        answer = "Paris is the capital of France."
        self.assertFalse(judge(build_relevancy_prompt(question, answer)))
