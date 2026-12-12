"""Measure warm HTTP throughput and end-to-end latency on the local recommendation API."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode

import numpy as np

from .retrieval import read_json


def query(connection, user, weight):
    params = {"user_id": user, "k": 10, "mmr_lambda": weight}
    start = perf_counter()
    connection.request("GET", "/recommend?" + urlencode(params))
    response = connection.getresponse()
    payload = json.loads(response.read())
    elapsed = (perf_counter() - start) * 1000
    expected = "recgcl" if weight == 1 else "recgcl_mmr"
    if response.status != 200 or payload["user_id"] != user or payload["strategy"] != expected:
        raise RuntimeError(f"Unexpected recommendation response for {user}: {payload}")
    return elapsed


def measure(port, workload, clients, weight):
    def run(conn, users):
        return [query(conn, user, weight) for user in users]

    with ExitStack() as stack:
        connections = []
        for user in workload[:clients]:
            conn = HTTPConnection("127.0.0.1", port, timeout=30)
            stack.callback(conn.close)
            query(conn, user, weight)
            connections.append(conn)
        with ThreadPoolExecutor(max_workers=clients) as pool:
            start = perf_counter()
            futures = [pool.submit(run, conn, workload[i::clients]) for i, conn in enumerate(connections)]
            times = [t for future in futures for t in future.result()]
            duration = perf_counter() - start
    return (len(times) / duration, *np.percentile(times, [50, 95]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--requests", type=int, default=600)
    parser.add_argument("--weight", type=float, default=1.0)
    args = parser.parse_args()
    if not 0 <= args.weight <= 1 or not all(1 <= c <= args.requests for c in args.clients):
        parser.error("Use weight in [0, 1] and 1 <= clients <= requests")
    tokens = read_json(args.snapshot / "id_mapping.json")["users"]
    history = read_json(args.snapshot / "user_history.json")
    users = [user for user, seen in zip(tokens, history) if user is not None and seen]
    if not users:
        parser.error("No warm users in the snapshot")
    workload = np.random.default_rng(2020).choice(users, args.requests).tolist()
    for clients in args.clients:
        qps, p50, p95 = measure(args.port, workload, clients, args.weight)
        print(f"clients={clients} requests={args.requests} qps={qps:.1f} p50_ms={p50:.2f} p95_ms={p95:.2f}")
