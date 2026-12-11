import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from .app import app
from .retrieval import Retrieval


class RecommendationApiTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name)
        np.save(path / "user_embeddings.npy", np.ones((3, 1), dtype=np.float32))
        np.save(path / "item_embeddings.npy", np.array([[10], [5], [3], [2]], dtype=np.float32))
        manifest = dict(format_version=1, scoring="inner_product", padding_id=0,
                        user_count=2, item_count=3, embedding_dim=1)
        (path / "manifest.json").write_text(json.dumps(manifest))
        (path / "id_mapping.json").write_text(json.dumps({
            "users": [None, "007", "done"], "items": [None, "seen", "b", "c"]
        }))
        (path / "user_history.json").write_text(json.dumps([[], [1], [1, 2, 3]]))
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
                    "user_id": "007",
                    "recommendations": [
                        {"item_id": item, "score": score} for item, score in self.engine.search("007", k)
                    ],
                })
            self.assertEqual(client.get("/recommend", params={"user_id": "done"}).json(),
                             {"user_id": "done", "recommendations": []})
            self.assertEqual(client.get("/recommend", params={"user_id": "7"}).status_code, 404)
            invalid = [{}, {"user_id": ""}]
            invalid.extend({"user_id": "007", "k": k} for k in (0, 101, "x"))
            for params in invalid:
                self.assertEqual(client.get("/recommend", params=params).status_code, 422)

    def test_missing_index_prevents_startup(self):
        with self.assertRaises(FileNotFoundError), TestClient(app):
            pass
