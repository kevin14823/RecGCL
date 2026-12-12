"""Exercise the CLI index builder and the ASGI app across a real HTTP connection."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from threading import Thread
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import uvicorn


def write_snapshot(path):
    users = [None, "007", "7"]
    items = [None, "seen", "anchor", "similar", "different"]
    np.save(path / "user_embeddings.npy", np.array([[0, 0], [1, 0], [0, 1]], dtype="float32"))
    # Padding and previously seen items would outrank the other candidates.
    np.save(path / "item_embeddings.npy",
            np.array([[99, 99], [8, 8], [4, 0], [3, 0], [2, 5]], dtype="float32"))
    manifest = dict(format_version=1, scoring="inner_product", padding_id=0,
                    embedding_dim=2, user_count=2, item_count=4)
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "id_mapping.json").write_text(json.dumps(dict(users=users, items=items)))
    (path / "user_history.json").write_text(json.dumps([[], [1], [4]]))


@contextmanager
def live_api(path, method):
    config = uvicorn.Config("serving.app:app", log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    with patch.dict(os.environ, RECGCL_SNAPSHOT=str(path), RECGCL_METHOD=method), socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Recommendation API failed to start")
                time.sleep(0.02)
            yield f"http://127.0.0.1:{port}/recommend"
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("Recommendation API failed to stop")


def request_recommendations(endpoint, user, options):
    query = urlencode({"user_id": user, "k": 2, **options})
    with urlopen(f"{endpoint}?{query}", timeout=10) as response:
        return json.load(response)


class ServingEndToEndTest(unittest.TestCase):
    def test_index_to_http(self):
        # These expectations follow directly from the two vector coordinates.
        cases = [
            ("007", {}, "recgcl", [("anchor", 4), ("similar", 3)]),
            ("7", {}, "recgcl", [("seen", 8), ("anchor", 0)]),
            ("007", {"mmr_lambda": 0}, "recgcl_mmr", [("anchor", 4), ("different", 2)]),
            ("new", {"mmr_lambda": 0}, "popularity", [("seen", 1), ("different", 1)]),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            write_snapshot(path)
            for method in ("flat", "hnsw"):
                with self.subTest(method=method):
                    subprocess.run([sys.executable, "-m", "serving.retrieval", "build",
                                    str(path), "--method", method], check=True, timeout=30,
                                   stdout=subprocess.DEVNULL)
                    with live_api(path, method) as endpoint, ThreadPoolExecutor(max_workers=4) as pool:
                        results = [pool.submit(request_recommendations, endpoint, user, options)
                                   for user, options, _, _ in cases]
                        for result, (user, _, strategy, expected) in zip(results, cases):
                            self.assertEqual(result.result(), {
                                "user_id": user, "strategy": strategy,
                                "recommendations": [{"item_id": i, "score": s} for i, s in expected],
                            })
