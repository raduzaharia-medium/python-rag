import unittest
from unittest.mock import patch

from modules import retrieval


class RerankingTests(unittest.TestCase):
    def test_switches_on_for_large_collections(self) -> None:
        self.assertFalse(retrieval.should_rerank(retrieval.RERANK_ABOVE))
        self.assertTrue(retrieval.should_rerank(retrieval.RERANK_ABOVE + 1))

    def test_can_be_forced(self) -> None:
        with patch.object(retrieval, "USE_RERANKER", True):
            self.assertTrue(retrieval.should_rerank(1))
        with patch.object(retrieval, "USE_RERANKER", False):
            self.assertFalse(retrieval.should_rerank(1_000_000))

    # runs the model, so the step keeps working while the collection is small
    def test_moves_the_matching_chunk_up(self) -> None:
        chunks = [
            "Database backups protect against data loss.",
            "Secrets should be kept in a secrets manager.",
            "A load balancer spreads incoming traffic across several servers.",
        ]
        order = retrieval.rerank("What does a load balancer do?", chunks, [0, 1, 2])
        self.assertLess(order.index(2), 2)
        self.assertCountEqual(order, [0, 1, 2])
