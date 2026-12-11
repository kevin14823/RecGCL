"""Measure single-thread, single-user retrieval on one exported snapshot."""

import argparse
from time import perf_counter_ns

import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from .retrieval import Retrieval


def benchmark(snapshot, k, limit, repeats):
    faiss.omp_set_num_threads(1)
    exact = Retrieval(snapshot, "matmul")
    rng = np.random.default_rng(2020)
    queries = rng.choice(exact.user_ids[1:], min(limit, len(exact.rows)), replace=False)
    truth = {uid: exact.search(uid, k) for uid in queries}
    for method in ("matmul", "flat", "hnsw"):
        engine = exact if method == "matmul" else Retrieval(snapshot, method)
        engine.load()
        recalls = []
        for uid in queries:
            hits = engine.search(uid, k)
            expected = truth[uid]
            if len(hits) != len(expected):
                raise AssertionError(f"Unexpected number of results for {uid}")
            if not hits:
                continue
            if method == "flat":
                np.testing.assert_allclose([s for _, s in hits], [s for _, s in expected],
                                           rtol=1e-4, atol=1e-5)
            recalls.append(len({i for i, _ in hits} & {i for i, _ in expected}) / len(expected))
        times = []
        for _ in range(repeats):
            for uid in queries:
                start = perf_counter_ns()
                engine.search(uid, k)
                times.append((perf_counter_ns() - start) / 1e6)
        p50, p95 = np.percentile(times, [50, 95])
        recall = np.mean(recalls) if recalls else float("nan")
        print(f"{method:6} queries={len(queries)}  recall@{k}={recall:.4f}  "
              f"p50_ms={p50:.3f}  p95_ms={p95:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--users", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.k, args.users, args.repeats) < 1:
        parser.error("k, users and repeats must be positive")
    with threadpool_limits(limits=1):
        benchmark(args.snapshot, args.k, args.users, args.repeats)
