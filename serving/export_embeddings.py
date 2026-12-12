"""Export and verify a RecGCL ranking snapshot from a trusted validation checkpoint."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from recbole.data.interaction import Interaction
from recbole.utils import init_seed

from recbole_gnn.model.general_recommender.recgcl import RecGCL
from recbole_gnn.quick_start import prepare_experiment_data
from recbole_gnn.utils import create_dataset


def write_json(path, value):
    with path.open("w", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, allow_nan=False)


def check_scores(directory, model, train):
    """Verify files as a consumer would, with the training-history serving filter."""
    users = np.load(directory / "user_embeddings.npy", mmap_mode="r")
    items = np.load(directory / "item_embeddings.npy", mmap_mode="r")
    with (directory / "user_history.json").open(encoding="utf-8") as file:
        history = json.load(file)
    with (directory / "id_mapping.json").open(encoding="utf-8") as file:
        mapping = json.load(file)
    sample = np.unique(np.linspace(1, train.user_num - 1, min(16, train.user_num - 1), dtype=int))
    interaction = Interaction({model.USER_ID: torch.from_numpy(sample.astype(np.int64))})
    oracle = model.full_sort_predict(interaction).reshape(len(sample), train.item_num).numpy()
    scores = users[sample] @ items.T
    np.testing.assert_allclose(scores, oracle, rtol=1e-4, atol=1e-5)
    train_users = train.inter_feat[train.uid_field].numpy()
    train_items = train.inter_feat[train.iid_field].numpy()
    for row, uid in enumerate(sample):
        seen = np.unique(train_items[train_users == uid])
        np.testing.assert_array_equal(history[uid], seen)
        np.testing.assert_equal(mapping["users"][uid], str(train.id2token(train.uid_field, int(uid))))
        eligible = np.ones(train.item_num, dtype=bool)
        eligible[0] = False
        eligible[seen] = False
        candidates = np.flatnonzero(eligible)
        k = min(10, len(candidates))
        order = candidates[np.argsort(-scores[row, candidates], kind="stable")[:k]]
        reference = np.sort(oracle[row, candidates])[::-1][:k]
        # Compare the oracle score of each selected ID, allowing numerical ties.
        np.testing.assert_allclose(oracle[row, order], reference, rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(
            [mapping["items"][iid] for iid in order], train.id2token(train.iid_field, order)
        )
    return len(sample)


def interaction_history(dataset, exclude=()):
    rows = [set() for _ in range(dataset.user_num)]
    users = dataset.inter_feat[dataset.uid_field].tolist()
    items = dataset.inter_feat[dataset.iid_field].tolist()
    for uid, iid in zip(users, items):
        if (uid, iid) not in exclude:
            rows[uid].add(iid)
    return [sorted(seen) for seen in rows]


@torch.no_grad()
def export(checkpoint, destination, dataset_dir=None, include_test=False):
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    if config["model"] != "RecGCL":
        raise ValueError(f"Expected a RecGCL checkpoint, got {config['model']}")
    cached = state.get("other_parameter") or {}
    if any(cached.get(key) is None for key in ("restore_user_e", "restore_item_e")):
        raise ValueError("Use a checkpoint saved after full-sort validation (missing ranking embeddings).")

    config["device"] = torch.device("cpu")
    config["use_gpu"] = False
    config["single_spec"] = True
    config["worker"] = 0
    if dataset_dir is not None:
        config["data_path"] = str(dataset_dir)
    if not Path(config["data_path"]).is_dir():
        raise FileNotFoundError("Pass --dataset-dir pointing to the original dataset directory.")
    # Rebuild the original split without reading or writing a different run's caches.
    with tempfile.TemporaryDirectory() as cache:
        config["checkpoint_dir"] = cache
        for key in ("dataset_save_path", "dataloaders_save_path"):
            config[key] = None
        config["save_dataset"] = config["save_dataloaders"] = False
        init_seed(config["seed"], config["reproducibility"])
        loaders, noise_pairs = prepare_experiment_data(config, create_dataset(config))
        train = loaders[0].dataset
        if include_test:
            test_items = interaction_history(loaders[2].dataset, set(map(tuple, noise_pairs)))
        del loaders
    model = RecGCL(config, train)
    model.load_state_dict(state["state_dict"])
    model.eval()
    users, items, layers = model.forward()
    del layers
    for vectors, key in ((users, "restore_user_e"), (items, "restore_item_e")):
        if not torch.isfinite(vectors).all():
            raise ValueError(f"Non-finite values in {key}")
        if vectors.shape != cached[key].shape or not torch.allclose(
            vectors, cached[key], rtol=1e-4, atol=1e-5
        ):
            raise ValueError("Training graph does not reproduce the checkpoint. Check data, split and environment.")
    model.load_other_parameter(cached)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "snapshot"
        stage.mkdir()
        np.save(stage / "user_embeddings.npy", users.numpy())
        np.save(stage / "item_embeddings.npy", items.numpy())
        mapping = {
            name: [None] + [str(token) for token in train.field2id_token[field][1:]]
            for name, field in (("users", train.uid_field), ("items", train.iid_field))
        }
        write_json(stage / "id_mapping.json", mapping)
        write_json(stage / "user_history.json", interaction_history(train))
        if include_test:
            write_json(stage / "test_items.json", test_items)
        checked = check_scores(stage, model, train)
        write_json(stage / "manifest.json", {
            "format_version": 1, "model": "RecGCL", "dataset": config["dataset"],
            "checkpoint": checkpoint.name, "epoch": state["epoch"], "seed": config["seed"],
            "scoring": "inner_product", "padding_id": 0, "history_split": "train",
            "user_count": train.user_num - 1, "item_count": train.item_num - 1,
            "embedding_dim": users.shape[1], "verified_users": checked,
        })
        stage.rename(destination)
    print(f"Exported {destination}: {train.user_num - 1} users, {train.item_num - 1} items, "
          f"{users.shape[1]} dimensions. Verified full-sort scores and filtered top-10 for {checked} users.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local RecGCL .pth file")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--dataset-dir", type=Path, help="Original dataset folder, e.g. dataset/ml-1m")
    parser.add_argument("--include-test", action="store_true",
                        help="Include offline test positives for serving benchmarks")
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.dataset_dir, args.include_test)


if __name__ == "__main__":
    main()
