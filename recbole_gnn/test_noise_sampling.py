import random
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from recbole_gnn.quick_start import add_noise_interactions, prepare_experiment_data


class NoiseSamplingTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        random.seed(2020)

    def test_dataset_wide_count_and_rounding(self):
        for size, expected in [(0, 0), (99, 0), (100, 1), (199, 1), (200, 2)]:
            with self.subTest(size=size):
                users = list(range(1, size + 1))
                items = [1 + u % 7 for u in users]
                augmented_users, augmented_items, pairs = add_noise_interactions(users, items)
                self.assertEqual(len(pairs), expected)
                self.assertEqual(augmented_users[:size], users)
                self.assertEqual(augmented_items[:size], items)
                self.assertEqual(list(zip(augmented_users[size:], augmented_items[size:])), pairs)

    def test_distinct_real_unseen_pairs_and_repeatability(self):
        users = [1, 2, 3, 4] * 250 + [0, 9]
        items = [2, 5, 19, 24] * 250 + [98, 0]
        pairs = add_noise_interactions(users, items)[2]
        self.assertEqual(len(set(pairs)), 10)
        self.assertFalse(set(pairs).intersection(zip(users, items)))
        self.assertTrue(all(u in {1, 2, 3, 4} and i in {2, 5, 19, 24} for u, i in pairs))
        random.seed(2020)
        self.assertEqual(add_noise_interactions(users, items, 4, 4, 20)[2], pairs)

    def test_reserving_negatives_and_insufficient_capacity(self):
        users = [1, 2, 3] * 100
        items = [2, 4, 6] * 100
        pairs = add_noise_interactions(users, items, reserve_negative=True)[2]
        self.assertEqual(Counter(u for u, _ in pairs), {1: 1, 2: 1, 3: 1})
        with self.assertRaisesRegex(ValueError, "only 3 available"):
            add_noise_interactions(users * 2, items * 2, reserve_negative=True)
        with self.assertRaisesRegex(ValueError, "only 0 available"):
            add_noise_interactions([1] * 100, [5] * 100)

    def test_padding_does_not_count_toward_target(self):
        self.assertEqual(add_noise_interactions([1] * 99 + [0, 1], [1] * 100 + [0])[2], [])

    def test_training_data_and_cache(self):
        original = pd.DataFrame({'u': range(1, 206), 'i': [1, 3, 7, 8, 11] * 41,
                                 'timestamp': range(205)})
        dataset = SimpleNamespace(inter_feat=original.copy(), uid_field='u', iid_field='i')
        config = dict(noise=False, train_neg_sample_args={}, num_noise=None,
                      checkpoint_dir='saved', dataloaders_save_path='clean.pth')
        with patch('recbole_gnn.quick_start.data_preparation', return_value=('train', 'valid', 'test')) as split:
            self.assertEqual(prepare_experiment_data(config, dataset)[1], [])
            split.assert_called_once_with(config, dataset)
            config['noise'] = True
            loaders, pairs = prepare_experiment_data(config, dataset)
            self.assertEqual(loaders, ('train', 'valid', 'test'))
            self.assertEqual(len(pairs), 2)
            self.assertEqual(len(dataset.inter_feat), 207)
            pd.testing.assert_frame_equal(dataset.inter_feat.iloc[:205], original)
            injected = dataset.inter_feat.iloc[205:]
            self.assertEqual(list(zip(injected.u, injected.i)), pairs)
            self.assertEqual(list(injected.timestamp), [u - 1 for u, _ in pairs])
            split_config = split.call_args.args[0]
            self.assertNotEqual(split_config['checkpoint_dir'], config['checkpoint_dir'])
            self.assertIsNone(split_config['dataloaders_save_path'])
