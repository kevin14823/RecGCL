import logging
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import accumulate
from logging import getLogger
from pathlib import Path

import numpy as np
import pandas as pd
from recbole.utils import init_logger, init_seed, set_color

from recbole_gnn.config import Config
from recbole_gnn.utils import create_dataset, data_preparation, get_model, get_trainer


def run_recbole_gnn(model=None, dataset=None, config_file_list=None, config_dict=None, saved=True):
    """
    A fast running API, which includes the complete process of training and testing a model on a specified dataset.
    """
    # configurations initialization
    config = Config(model=model, dataset=dataset, config_file_list=config_file_list, config_dict=config_dict)
    try:
        assert config["enable_sparse"] in [True, False, None]
    except AssertionError:
        raise ValueError("Your config `enable_sparse` must be `True` or `False` or `None`")
    init_seed(config['seed'], config['reproducibility'])

    # logger initialization
    init_logger(config)
    logger = getLogger()
    logger.info(config)

    # dataset filtering
    dataset = create_dataset(config)
    logger.info(dataset)

    (train_data, valid_data, test_data), noise_pairs = prepare_experiment_data(config, dataset)

    init_seed(config['seed'], config['reproducibility'])
    model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
    logger.info(model)

    # trainer loading and initialization
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)

    if noise_pairs:
        trainer.noise_pairs = noise_pairs

    # model training
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=saved, show_progress=config['show_progress']
    )

    # model evaluation，將 noise_pairs 傳入 evaluate
    test_result = trainer.evaluate(
        test_data, load_best_model=saved, show_progress=config['show_progress'], test=True)

    logger.info(set_color('best valid ', 'yellow') + f': {best_valid_result}')
    logger.info(set_color('test result', 'yellow') + f': {test_result}')

    return {
        'best_valid_score': best_valid_score,
        'valid_score_bigger': config['valid_metric_bigger'],
        'best_valid_result': best_valid_result,
        'test_result': test_result
    }


def add_noise_interactions(
    user_list, item_list, n_users=None, n_items=None, num_noise=None, *, reserve_negative=False
):
    """Add one distinct unseen pair per 100 real interactions, counted dataset-wide.

    The three optional positional arguments support calls using the old interval API.
    """
    users, items = list(user_list), list(item_list)
    if len(users) != len(items):
        raise ValueError("User and item lists must have the same length")

    histories = defaultdict(set)
    catalog = set()
    real_count = 0
    for user, item in zip(users, items):
        if user > 0 and item > 0:
            histories[user].add(item)
            catalog.add(item)
            real_count += 1

    target = real_count // 100
    if target == 0:
        return users, items, []

    catalog = sorted(catalog)
    eligible_users = list(histories)
    # Give each user one slot per unseen item, less one if BPR needs a negative.
    capacities = (max(0, len(catalog) - len(histories[u]) - int(reserve_negative))
                  for u in eligible_users)
    ends = list(accumulate(capacities))
    if target > ends[-1]:
        raise ValueError(f"Cannot inject {target} distinct noise pairs: only {ends[-1]} available")

    slots = random.sample(range(ends[-1]), target)
    quotas = Counter(eligible_users[bisect_right(ends, slot)] for slot in slots)
    noise_pairs = []
    for user, quota in quotas.items():
        seen = histories[user]
        if len(seen) + quota > len(catalog) // 2:
            available = [item for item in catalog if item not in seen]
            chosen = random.sample(available, quota)
        else:
            chosen = []
            while len(chosen) < quota:
                item = random.choice(catalog)
                if item not in seen:
                    seen.add(item)
                    chosen.append(item)
        noise_pairs.extend((user, item) for item in chosen)

    users.extend(user for user, _ in noise_pairs)
    items.extend(item for _, item in noise_pairs)
    return users, items, noise_pairs


def prepare_experiment_data(config, dataset):
    if not config['noise']:
        return data_preparation(config, dataset), []

    original = dataset.inter_feat
    uid, iid = dataset.uid_field, dataset.iid_field
    negative_sampling = config['train_neg_sample_args'] or {}
    _, _, noise_pairs = add_noise_interactions(
        original[uid], original[iid],
        reserve_negative=negative_sampling.get('distribution') in ('uniform', 'popularity'),
    )
    logger = getLogger()
    if config['num_noise'] is not None:
        logger.warning("Ignoring the legacy num_noise interval. Misclicks use 1% of original interactions.")
    logger.info("Generated %d distinct noise pairs (1%% of real interactions, rounded down).", len(noise_pairs))
    if not noise_pairs:
        return data_preparation(config, dataset), []

    noise = pd.DataFrame(noise_pairs, columns=[uid, iid])
    if len(original.columns) > 2:
        # Borrow an interaction context (e.g. timestamp) from the same user.
        positions = original.groupby(uid, sort=False).indices
        noise = original.iloc[[random.choice(positions[u]) for u, _ in noise_pairs]].copy()
        noise[iid] = [i for _, i in noise_pairs]
    dataset.inter_feat = pd.concat([original, noise], ignore_index=True)

    # RecBole's split cache key omits noise. Isolate these splits from clean runs.
    split_config = deepcopy(config)
    fingerprint = sha256(np.asarray(noise_pairs, dtype='<i8').tobytes()).hexdigest()
    cache_dir = Path(config['checkpoint_dir']) / ('misclick-1pct-' + fingerprint)
    split_config['checkpoint_dir'] = str(cache_dir)
    split_config['dataloaders_save_path'] = None
    return data_preparation(split_config, dataset), noise_pairs


def objective_function(config_dict=None, config_file_list=None, saved=True):
    r""" The default objective_function used in HyperTuning

    Args:
        config_dict (dict, optional): Parameters dictionary used to modify experiment parameters. Defaults to ``None``.
        config_file_list (list, optional): Config files used to modify experiment parameters. Defaults to ``None``.
        saved (bool, optional): Whether to save the model. Defaults to ``True``.
    """

    config = Config(config_dict=config_dict, config_file_list=config_file_list)
    try:
        assert config["enable_sparse"] in [True, False, None]
    except AssertionError:
        raise ValueError("Your config `enable_sparse` must be `True` or `False` or `None`")
    init_seed(config['seed'], config['reproducibility'])
    logging.basicConfig(level=logging.ERROR)
    dataset = create_dataset(config)
    (train_data, valid_data, test_data), noise_pairs = prepare_experiment_data(config, dataset)
    init_seed(config['seed'], config['reproducibility'])
    model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)
    if noise_pairs:
        trainer.noise_pairs = noise_pairs
    best_valid_score, best_valid_result = trainer.fit(train_data, valid_data, verbose=False, saved=saved)
    test_result = trainer.evaluate(test_data, load_best_model=saved)

    return {
        'model': config['model'],
        'best_valid_score': best_valid_score,
        'valid_score_bigger': config['valid_metric_bigger'],
        'best_valid_result': best_valid_result,
        'test_result': test_result
    }
