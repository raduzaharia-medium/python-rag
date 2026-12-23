"""Compares embedding models on the harder retrieval questions.

Run it with:  python compare_embedders.py
"""

import time
import unittest

from sentence_transformers import SentenceTransformer

from modules.chunking import load_chunks
from modules.loading import EMBEDDER_REPO, download
from tests.helpers import cosine
from tests.test_retrieval_hard import CASES, TOP_K

# model -> the prompt names it wants for questions and for documents
MODELS: dict[str, tuple[str | None, str | None]] = {
    "sentence-transformers/all-MiniLM-L6-v2": (None, None),
    EMBEDDER_REPO: ("SearchQuery", "Document"),
}


def evaluate(repo_id: str, query_prompt: str | None, doc_prompt: str | None) -> None:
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


if __name__ == "__main__":
    for name, (query_prompt, doc_prompt) in MODELS.items():
        evaluate(name, query_prompt, doc_prompt)
