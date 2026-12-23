"""Shared setup for the tests."""

from functools import cache
from math import sqrt
from typing import TYPE_CHECKING

from modules.loading import load_llm

if TYPE_CHECKING:
    from mlx_lm import Model, Tokenizer


@cache
def model_and_tokenizer() -> "tuple[Model, Tokenizer]":
    """Load the language model once for the whole test run."""
    return load_llm()


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (sqrt(sum(x * x for x in a)) * sqrt(sum(y * y for y in b)))
