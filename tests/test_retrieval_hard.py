"""Harder retrieval questions, for measuring changes to retrieval.

They avoid the documents' own wording, and some need two paragraphs.
"""

import unittest

import chromadb

from modules.chunking import load_chunks
from modules.retrieval import rank
from modules.store import embed_documents

# question -> text identifying each paragraph needed to answer it
CASES: dict[str, list[str]] = {
    # paraphrased
    "How do I stop the bot from saying something dangerous to a sick person?": [
        "Guardrails are mechanisms"
    ],
    "What keeps my app running when a vendor has an outage?": ["Model gateways"],
    "Why would the assistant make things up less if it can look things up?": [
        "Retrieval Augmented Generation (RAG) is"
    ],
    "How big should the pieces of my files be?": ["Chunking strategy"],
    "I already use Postgres. Where can I keep my vectors?": ["Vector databases"],
    "How can a computer tell that two sentences mean the same thing?": [
        "Embedding models convert"
    ],
    "Why should instructions to the model be kept under version control?": [
        "Prompt management"
    ],
    # two paragraphs
    "How is quality checked both before release and after it?": [
        "Online evaluation",
        "Observability in LLM",
    ],
    "What happens to a document and then to a question, and how should the "
    "document be split?": ["A RAG pipeline consists", "Chunking strategy"],
    "How can I catch a model update that makes answers worse?": [
        "Prompt management",
        "Observability in LLM",
    ],
    "How is running these models in production different, and what should be "
    "watched?": ["LLMOps refers", "Observability in LLM"],
}

TOP_K = 3


class HardRetrievalTests(unittest.TestCase):
    def test_recall(self) -> None:
        chunks, metadata = load_chunks("./docs")
        collection = chromadb.EphemeralClient().get_or_create_collection(name="hard")
        collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            embeddings=embed_documents(chunks, metadata),
            documents=chunks,
            metadatas=metadata,
        )
        total = 0.0
        for question, needed in CASES.items():
            ranked = [chunk for chunk, _ in rank(collection, question)]
            # position of each needed paragraph, 1 being the best match
            ranks = [
                next(r for r, chunk in enumerate(ranked, start=1) if text in chunk)
                for text in needed
            ]
            recall = sum(rank <= TOP_K for rank in ranks) / len(needed)
            total += recall
            print(f"\nrecall {recall:.2f}  ranks {ranks}  {question}")

        average = total / len(CASES)
        print(f"\naverage recall@{TOP_K}: {average:.2f}")
        self.assertGreaterEqual(average, 0.8)
