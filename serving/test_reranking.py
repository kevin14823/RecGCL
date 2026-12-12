import unittest

import numpy as np

from .reranking import mmr


class RerankingTest(unittest.TestCase):
    def test_tradeoff_preserves_anchor_and_original_scores(self):
        hits = [("a", -1), ("b", -1.1), ("c", -1.2), ("d", -2)]
        vectors = [[1, 0], [2, 0], [0, 1], [-1, 0]]
        self.assertEqual(mmr(hits, vectors, 2, 1), hits[:2])
        self.assertEqual(mmr(hits, vectors, 2, 0.5), [hits[0], hits[2]])
        self.assertEqual(mmr(hits, vectors, 2, 0), [hits[0], hits[3]])
        # c is orthogonal to both a and d, so its maximum similarity is smaller.
        self.assertEqual(mmr(hits, vectors, 3, 0), [hits[0], hits[3], hits[2]])

    def test_ties_zero_vectors_and_short_lists(self):
        hits = [("a", 1), ("b", 1), ("c", 1)]
        self.assertEqual(mmr(hits, np.zeros((3, 2)), 10, 0.5), hits)
        self.assertEqual(mmr([], [], 3, 0.5), [])
