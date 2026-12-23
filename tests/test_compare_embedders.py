"""Compares embedding models on the harder retrieval questions.

Skipped by default because it loads a 1.5 GB model. To run it:
    COMPARE_EMBEDDERS=1 python -m unittest tests.test_compare_embedders -v
"""

import os
import time
import unittest

from sentence_transformers import SentenceTransformer

from modules.chunking import load_chunks
from modules.loading import EMBEDDER_REPO, download
from tests.helpers import cosine
from tests.test_retrieval_hard import CASES, TOP_K

# model -> the prompt names it wants for questions and for documents
MODELS: dict[str, tuple[str | None, str | None]] = {
    EMBEDDER_REPO: (None, None),
    "google/embeddinggemma-2": ("SearchQuery", "Document"),
}


def evaluate(repo_id: str, query_prompt: str | None, doc_prompt: str | None) -> float:
    """Print a report for one model and return its average recall."""
    model = SentenceTransformer(str(download(repo_id)))
    chunks = load_chunks("./docs")[0]

    start = time.perf_counter()
    vectors = model.encode(chunks, prompt_name=doc_prompt).tolist()
    doc_seconds = time.perf_counter() - start

    recall = 0.0
    top1 = 0
    all_ranks: list[list[int]] = []
    for question, needed in CASES.items():
        query = model.encode(question, prompt_name=query_prompt).tolist()
        ranked = sorted(
            range(len(chunks)),
            key=lambda i: cosine(query, vectors[i]),
            reverse=True,
        )
        ranks = [
            next(r for r, i in enumerate(ranked, start=1) if text in chunks[i])
            for text in needed
        ]
        all_ranks.append(ranks)
        recall += sum(rank <= TOP_K for rank in ranks) / len(needed)
        top1 += min(ranks) == 1

    print(f"\n{repo_id}")
    print(f"  vector size:      {len(vectors[0])}")
    print(f"  recall@{TOP_K}:         {recall / len(CASES):.2f}")
    print(f"  best match first: {top1} of {len(CASES)}")
    print(f"  embedding docs:   {doc_seconds:.2f} s for {len(chunks)} chunks")
    for question, ranks in zip(CASES, all_ranks):
        print(f"  {str(ranks):8} {question}")
    return recall / len(CASES)


@unittest.skipUnless(os.environ.get("COMPARE_EMBEDDERS") == "1", "opt-in comparison")
class CompareEmbeddersTests(unittest.TestCase):
    def test_candidate_beats_current(self) -> None:
        current, candidate = [
            evaluate(name, query_prompt, doc_prompt)
            for name, (query_prompt, doc_prompt) in MODELS.items()
        ]
        self.assertGreaterEqual(candidate, 0.8)
        self.assertGreater(candidate, current)
