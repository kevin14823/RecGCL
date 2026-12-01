import random
import unittest

from recbole_gnn.quick_start import add_noise_interactions


class NoiseSamplingTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        random.seed(2020)

    def test_highest_real_id_and_original_cadence(self):
        users = [1, 1, 2, 2]
        items = [1, 2, 3, 1]
        new_users, new_items, noise = add_noise_interactions(users, items, 2, 3, 1)
        self.assertEqual(noise, [(1, 3), (1, 3), (2, 2), (2, 2)])
        self.assertEqual(list(zip(new_users, new_items))[::2], list(zip(users, items)))
        self.assertEqual(list(zip(new_users, new_items))[1::2], noise)

    def test_gaps_padding_and_short_histories(self):
        users = [1, 1, 1, 1, 2, 3, 4, 5, 6]
        items = [4, 4, 4, 4, 0, 17, 38, 52, 99]

        def sample():
            return add_noise_interactions(users, items, 6, 6, 2)[2]

        first = sample()
        self.assertEqual(len(first), 2)
        self.assertTrue(all(u == 1 and i in {17, 38, 52, 99} for u, i in first))
        random.seed(2020)
        self.assertEqual(sample(), first)

    def test_full_histories_and_reserved_negative(self):
        users, items = [1, 1, 1, 2, 2], [1, 2, 3, 1, 2]
        self.assertEqual(add_noise_interactions(users, items, 2, 3, 1)[2], [(2, 3), (2, 3)])
        augmented = add_noise_interactions(users, items, 2, 3, 1, reserve_negative=True)
        self.assertEqual(augmented, (users, items, []))

    def test_dense_users_can_still_supply_bpr_negatives(self):
        users = [1, 1, 1, 1, 2, 3, 4]
        items = [1, 1, 1, 1, 2, 3, 4]
        _, _, noise = add_noise_interactions(users, items, 4, 4, 1, reserve_negative=True)
        injected = [i for u, i in noise if u == 1]
        self.assertEqual(len(injected), 4)
        self.assertTrue(set(injected) < {2, 3, 4})

    def test_invalid_interval(self):
        for interval in (0, -1, 1.5):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                add_noise_interactions([1], [1], 1, 1, interval)
