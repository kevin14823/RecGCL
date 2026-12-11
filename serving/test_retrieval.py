import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .retrieval import Retrieval


class RetrievalTest(unittest.TestCase):
    def test_persisted_indexes_and_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            # Padding would win. The only unseen choices for u are negative and tied.
            np.save(path / "user_embeddings.npy", np.ones((4, 1), dtype="float32"))
            vectors = np.array([100, 10, 9, 8, 7, 6, -1, -1], dtype="float32")[:, None]
            np.save(path / "item_embeddings.npy", vectors)
            (path / "manifest.json").write_text(json.dumps(dict(format_version=1,
                 scoring="inner_product", padding_id=0, embedding_dim=1, user_count=3, item_count=7)))
            (path / "id_mapping.json").write_text(json.dumps(dict(
                users=[None, "u", "v", "w"], items=[None, "a", "b", "c", "d", "e", "f", "g"])))
            (path / "user_history.json").write_text(json.dumps([[], [1, 2, 3, 4, 5], list(range(1, 8)), []]))
            for method in ("matmul", "flat", "hnsw"):
                if method != "matmul":
                    Retrieval(path, method).build()
                engine = Retrieval(path, method)
                engine.load()
                self.assertEqual(engine.search("u", 10), [("f", -1.0), ("g", -1.0)])
                self.assertEqual(engine.search("w", 2), [("a", 10.0), ("b", 9.0)])
                self.assertEqual(engine.search("v"), [])
                with self.assertRaises(KeyError):
                    engine.search("missing")
                with self.assertRaises(ValueError):
                    engine.search("u", 0)
            vectors[1] = 11
            np.save(path / "item_embeddings.npy", vectors)
            with self.assertRaises(FileNotFoundError):
                Retrieval(path, "flat").load()
