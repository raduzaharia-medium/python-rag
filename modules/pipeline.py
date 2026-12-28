"""The whole path from a question to an answer, shared by query.py and scoring."""

from typing import TYPE_CHECKING, NamedTuple

import chromadb

from modules.decider import context_helps
from modules.generation import generate_answer, split_question
from modules.retrieval import retrieve

if TYPE_CHECKING:
    from mlx_lm import Model, Tokenizer

UNKNOWN = "I don't know. Nothing in the documents matches."


class Result(NamedTuple):
    answer: str
    parts: list[str]  # the separate questions, if it was a compound one
    sources: list[chromadb.Metadata]  # empty when the answer is UNKNOWN


def answer_question(
    model: "Model",
    tokenizer: "Tokenizer",
    collection: chromadb.Collection,
    question: str,
) -> Result:
    # A question asking two things is also searched one thing at a time
    parts = split_question(model, tokenizer, question)

    # Find the 3 best chunks, and the best one for each part
    found = retrieve(collection, question, parts)
    chunks = [chunk for chunk, _ in found]

    # Without useful context the model would only be answering from memory
    if not found or not context_helps(question, chunks):
        return Result(UNKNOWN, parts, [])

    answer = generate_answer(model, tokenizer, question, chunks)
    return Result(answer, parts, [metadata for _, metadata in found])
