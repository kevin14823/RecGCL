import math
import unittest

import numpy as np

from .benchmark_quality import list_diversity, ranking_metrics


class QualityMetricTest(unittest.TestCase):
    def test_short_ranked_list_with_two_positives(self):
        recall, ndcg = ranking_metrics([3, 2], {1, 2}, k=10)
        self.assertEqual(recall, 0.5)
        self.assertAlmostEqual(ndcg, (1 / math.log2(3)) / (1 + 1 / math.log2(3)))
        self.assertEqual(ranking_metrics([], {1}, k=10), (0, 0))

    def test_diversity_ignores_self_pairs(self):
        vectors = np.array([[2., 0.], [-1., 0.], [0., 0.]])
        self.assertAlmostEqual(list_diversity(vectors), (2 + 1 + 1) / 3)
