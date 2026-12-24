"""Finds the chunks for a question: vector and keyword search, then maybe a reranker."""

import math
import re
from collections import Counter
from functools import cache

import chromadb

from modules.loading import load_reranker
from modules.store import embed_query

# Scores are fused by rank: each list adds weight / (RANK_OFFSET + position)
RANK_OFFSET = 10
KEYWORD_WEIGHT = 0.2  # higher values lowered recall on the hard questions

# None decides by collection size. True or False forces the reranker on or off.
USE_RERANKER: bool | None = None
# A guess, not a measurement: at 31 chunks the reranker lowered recall from 0.91
# to 0.86. Check it against your own questions once the collection has grown.
RERANK_ABOVE = 500  # chunks
CANDIDATES = 10  # how many chunks the reranker reads

# Below this similarity to the closest chunk, the documents don't cover the
# question. On the current documents, unrelated questions scored up to 0.62 and
# answerable ones from 0.64, so check it again when the documents change.
MIN_SIMILARITY = 0.63

# loaded on first use, so it costs nothing while the collection is small
reranker = cache(load_reranker)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_search(question: str, chunks: list[str]) -> list[int]:
    """BM25: the positions of chunks sharing words with the question, best first."""
    k1, b = 1.5, 0.75
    counts = [Counter(words(chunk)) for chunk in chunks]
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / len(lengths)
    scores = [0.0] * len(chunks)
    for word in set(words(question)):
        matches = sum(word in count for count in counts)
        rarity = math.log(1 + (len(chunks) - matches + 0.5) / (matches + 0.5))
        for i, count in enumerate(counts):
            found = count[word]
            penalty = k1 * (1 - b + b * lengths[i] / average)
            scores[i] += rarity * found * (k1 + 1) / (found + penalty)
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [i for i in ranked if scores[i] > 0]


def fuse(first: list[int], second: list[int], second_weight: float) -> list[int]:
    """Merge two rankings. Everything in the second must be in the first."""
    scores = {i: 1 / (RANK_OFFSET + rank) for rank, i in enumerate(first, start=1)}
    for rank, i in enumerate(second, start=1):
        scores[i] += second_weight / (RANK_OFFSET + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


def should_rerank(chunk_count: int) -> bool:
    if USE_RERANKER is None:
        return chunk_count > RERANK_ABOVE
    return USE_RERANKER


def rerank(question: str, chunks: list[str], order: list[int]) -> list[int]:
    """Let a second model reorder the first candidates."""
    top = order[:CANDIDATES]
    scores = reranker().predict([(question, chunks[i]) for i in top]).tolist()
    reranked = [i for _, i in sorted(zip(scores, top), key=lambda p: -p[0])]
    # its order is blended with the hybrid one rather than replacing it
    return fuse(top, reranked, 1.0) + order[CANDIDATES:]


def rank(
    collection: chromadb.Collection, question: str
) -> list[tuple[str, chromadb.Metadata]]:
    """Every chunk in the collection with its metadata, best match first."""
    results = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=len(collection.get()["ids"]),
    )
    chunks = results["documents"][0]
    metadata = results["metadatas"][0]

    # results are already in vector order, so that ranking is simply 0, 1, 2...
    hybrid = fuse(
        list(range(len(chunks))), keyword_search(question, chunks), KEYWORD_WEIGHT
    )

    if should_rerank(len(chunks)):
        hybrid = rerank(question, chunks, hybrid)

    return [(chunks[i], metadata[i]) for i in hybrid]


def matches(collection: chromadb.Collection, question: str) -> bool:
    """Whether any chunk is close enough to the question to be worth reading."""
    results = collection.query(
        query_embeddings=[embed_query(question)], n_results=1
    )
    # Chroma returns squared distances, and the vectors have length 1
    similarity = 1 - results["distances"][0][0] / 2
    return similarity >= MIN_SIMILARITY


def retrieve(
    collection: chromadb.Collection,
    question: str,
    parts: list[str] | None = None,
    top_k: int = 3,
) -> list[tuple[str, chromadb.Metadata]]:
    """The best chunks for the question, plus the best one for each of its parts.

    Parts only ever add chunks, so splitting can't push out what the whole
    question found. Nothing is returned if the documents don't cover it.
    """
    covered = [part for part in parts or [] if matches(collection, part)]
    if not covered and not matches(collection, question):
        return []

    found = rank(collection, question)[:top_k]
    for part in covered:
        best = rank(collection, part)[0]
        if best not in found:
            found.append(best)
    return found
