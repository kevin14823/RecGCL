"""Evaluate personalized serving rankings against test positives in the same export."""

import argparse
from pathlib import Path

import numpy as np

from .reranking import mmr
from .retrieval import Retrieval, read_json


def ranking_metrics(rows, truth, k):
    """Binary Recall and NDCG. Short recommendation lists keep the full ideal DCG."""
    discounts = 1 / np.log2(np.arange(2, k + 2))
    hits = np.array([row in truth for row in rows], dtype=bool)
    dcg = discounts[:len(hits)][hits].sum()
    return hits.sum() / len(truth), dcg / discounts[:min(len(truth), k)].sum()


def list_diversity(vectors):
    """Mean pairwise cosine distance. Requires at least two items."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    cosine = np.clip(unit @ unit.T, -1, 1)
    return 1 - cosine[np.triu_indices(len(unit), k=1)].mean()


def benchmark(snapshot, k, weights):
    engine = Retrieval(snapshot, "flat")
    engine.load()
    labels = read_json(snapshot / "test_items.json")
    if len(labels) != len(engine.users):
        raise ValueError("Test label rows must match user rows in this export")
    by_id = {item: idx for idx, item in enumerate(engine.item_ids) if idx}
    totals = np.zeros((len(weights), 3))
    users = positives = diversity_users = 0
    for uid, row in engine.rows.items():
        seen = engine.history[row]
        truth = set(labels[row]).difference(seen)
        if not seen or not truth:
            continue
        users += 1
        positives += len(truth)
        pool = engine.search(uid, max(50, k))
        vectors = engine.items[[by_id[item] for item, _ in pool]]
        if min(k, len(pool)) >= 2:
            diversity_users += 1
        for i, weight in enumerate(weights):
            hits = mmr(pool, vectors, k, weight)
            rows = [by_id[item] for item, _ in hits]
            totals[i, :2] += ranking_metrics(rows, truth, k)
            if len(rows) >= 2:
                totals[i, 2] += list_diversity(engine.items[rows].astype(np.float64))
    if not users:
        raise ValueError("No warm users with eligible test positives")
    print(f"users={users} eligible_test_pairs={positives} ild_users={diversity_users} k={k}")
    print("lambda  recall    ndcg      ild")
    for weight, (recall, ndcg, ild) in zip(weights, totals):
        diversity = ild / diversity_users if diversity_users else float("nan")
        print(f"{weight:6.2f}  {recall/users:.6f}  {ndcg/users:.6f}  {diversity:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--weights", type=float, nargs="+", default=[1, .75, .5, .25, 0])
    args = parser.parse_args()
    if not 1 <= args.k <= 100 or not all(0 <= w <= 1 for w in args.weights):
        parser.error("Use k in [1, 100] and weights in [0, 1]")
    benchmark(args.snapshot, args.k, args.weights)
