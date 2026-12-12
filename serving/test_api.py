import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from .app import app
from .cold_start import popular_items
from .retrieval import Retrieval


class RecommendationApiTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name)
        np.save(path / "user_embeddings.npy", np.ones((4, 1), dtype=np.float32))
        np.save(path / "item_embeddings.npy", np.array([[10], [5], [3], [2]], dtype=np.float32))
        manifest = dict(format_version=1, scoring="inner_product", padding_id=0,
                        user_count=3, item_count=3, embedding_dim=1)
        (path / "manifest.json").write_text(json.dumps(manifest))
        (path / "id_mapping.json").write_text(json.dumps({
            "users": [None, "007", "done", "empty"], "items": [None, "seen", "b", "c"]
        }))
        (path / "user_history.json").write_text(json.dumps([[], [1], [1, 2, 3], []]))
        env = patch.dict(os.environ, RECGCL_SNAPSHOT=str(path), RECGCL_METHOD="flat")
        env.start()
        self.addCleanup(env.stop)
        self.engine = Retrieval(path)

    def test_rankings_and_input_validation(self):
        self.engine.build()
        with TestClient(app) as client:
            for k in (1, 10):
                response = client.get("/recommend", params={"user_id": "007", "k": k})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {
                    "user_id": "007", "strategy": "recgcl",
                    "recommendations": [
                        {"item_id": item, "score": score} for item, score in self.engine.search("007", k)
                    ],
                })
            self.assertEqual(client.get("/recommend", params={"user_id": "done"}).json(),
                             {"user_id": "done", "strategy": "recgcl", "recommendations": []})
            invalid = [{}, {"user_id": ""}, {"user_id": "   "}]
            invalid.extend({"user_id": "007", "k": k} for k in (0, 101, "x"))
            for params in invalid:
                self.assertEqual(client.get("/recommend", params=params).status_code, 422)

    def test_cold_users_receive_training_popularity(self):
        self.engine.build()
        expected = [{"item_id": "seen", "score": 2}, {"item_id": "b", "score": 1},
                    {"item_id": "c", "score": 1}]
        with TestClient(app) as client:
            for user in ("7", "empty"):
                for k in (1, 10):
                    result = client.get("/recommend", params={"user_id": user, "k": k})
                    self.assertEqual(result.status_code, 200)
                    self.assertEqual(result.json(), {
                        "user_id": user, "strategy": "popularity", "recommendations": expected[:k],
                    })

    def test_mmr_api_modes(self):
        self.engine.build()
        with TestClient(app) as client:
            def query(user, weight):
                return client.get("/recommend", params={"user_id": user, "mmr_lambda": weight})
            warm = query("007", 0.5)
            self.assertEqual(warm.status_code, 200)
            self.assertEqual(warm.json()["strategy"], "recgcl_mmr")
            self.assertEqual([hit["item_id"] for hit in warm.json()["recommendations"]], ["b", "c"])
            self.assertEqual(query("done", 0).json()["recommendations"], [])
            self.assertEqual(query("unknown", 0.5).json()["strategy"], "popularity")
            self.assertEqual(query("007", 1).json(),
                             client.get("/recommend", params={"user_id": "007"}).json())
            for weight in (-0.1, 1.1, "nan"):
                self.assertEqual(query("007", weight).status_code, 422)

    def test_counts_distinct_users_and_excludes_padding_and_unobserved_items(self):
        ids = [None, "a", "b", "unused"]
        self.assertEqual(popular_items([[3], [0, 2, 2], [1]], ids), [("a", 1), ("b", 1)])
        self.assertEqual(popular_items([[], []], ids), [])

    def test_missing_index_prevents_startup(self):
        with self.assertRaises(FileNotFoundError), TestClient(app):
            pass
