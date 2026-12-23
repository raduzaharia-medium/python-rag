import unittest

from modules.store import embedder
from tests.helpers import cosine


def embed(text: str) -> list[float]:
    return embedder.encode(text).tolist()


class EmbeddingTests(unittest.TestCase):
    def test_has_expected_size(self) -> None:
        self.assertEqual(len(embed("hello")), 384)

    def test_is_repeatable(self) -> None:
        text = "Guardrails constrain model outputs."
        self.assertAlmostEqual(cosine(embed(text), embed(text)), 1.0, places=5)

    def test_similar_meaning_scores_higher(self) -> None:
        base = embed("The doctor prescribed medication to the patient.")
        similar = embed("A physician gave the sick person some medicine.")
        unrelated = embed("The stock market closed higher on Tuesday.")
        self.assertGreater(cosine(base, similar), cosine(base, unrelated) + 0.2)
