"""Harder retrieval questions, for comparing embedding models.

They avoid the documents' own wording, and some need two paragraphs.
"""

import unittest

from modules.chunking import load_chunks
from modules.store import embedder
from tests.helpers import cosine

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
        chunks = load_chunks("./docs")[0]
        vectors = embedder.encode(chunks).tolist()
        total = 0.0
        for question, needed in CASES.items():
            query = embedder.encode(question).tolist()
            ranked = sorted(
                range(len(chunks)),
                key=lambda i: cosine(query, vectors[i]),
                reverse=True,
            )
            # position of each needed paragraph, 1 being the best match
            ranks = [
                next(r for r, i in enumerate(ranked, start=1) if text in chunks[i])
                for text in needed
            ]
            recall = sum(rank <= TOP_K for rank in ranks) / len(needed)
            total += recall
            print(f"\nrecall {recall:.2f}  ranks {ranks}  {question}")

        average = total / len(CASES)
        print(f"\naverage recall@{TOP_K}: {average:.2f}")
        self.assertGreaterEqual(average, 0.8)
