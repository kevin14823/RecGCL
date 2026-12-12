"""Maximal marginal relevance for a relevance-sorted retrieval pool."""

import numpy as np


def mmr(candidates, vectors, k, weight):
    """Return original (item ID, score) pairs in greedy MMR order."""
    if not 0 <= weight <= 1 or k < 1:
        raise ValueError("Expected weight in [0, 1] and a positive k")
    size = min(k, len(candidates))
    if size <= 1 or weight == 1:
        return candidates[:size]

    scores = np.array([score for _, score in candidates], dtype=np.float64)
    span = scores.max() - scores.min()
    relevance = (scores - scores.min()) / span if span else np.zeros_like(scores)
    vectors = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)

    chosen = [0]  # Anchor the list with the highest-scoring retrieved item.
    selected = np.zeros(len(candidates), dtype=bool)
    redundancy = np.full(len(candidates), -np.inf)
    while len(chosen) < size:
        last = chosen[-1]
        selected[last] = True
        similarity = (np.clip(unit @ unit[last], -1, 1) + 1) / 2
        np.maximum(redundancy, similarity, out=redundancy)
        objective = weight * relevance - (1 - weight) * redundancy
        objective[selected] = -np.inf
        chosen.append(int(np.argmax(objective)))
    return [candidates[index] for index in chosen]
