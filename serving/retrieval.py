"""Build an inner-product FAISS index or query it using a raw RecBole user ID."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import faiss
import numpy as np


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


class Retrieval:
    def __init__(self, snapshot, method="flat"):
        if method not in ("flat", "hnsw", "matmul"):
            raise ValueError("Unknown retrieval method: " + method)
        self.method = method
        self.snapshot = Path(snapshot)
        manifest = read_json(self.snapshot / "manifest.json")
        if (manifest["format_version"], manifest["scoring"], manifest["padding_id"]) != (1, "inner_product", 0):
            raise ValueError("Expected a Phase 1 inner-product snapshot")
        mapping = read_json(self.snapshot / "id_mapping.json")
        self.user_ids = mapping["users"]
        self.item_ids = mapping["items"]
        self.rows = {token: row for row, token in enumerate(self.user_ids) if row}
        self.history = read_json(self.snapshot / "user_history.json")
        self.users = np.load(self.snapshot / "user_embeddings.npy", mmap_mode="r")
        self.items = np.load(self.snapshot / "item_embeddings.npy", mmap_mode="r")
        dim = manifest["embedding_dim"]
        if (self.users.shape != (manifest["user_count"] + 1, dim)
                or self.items.shape != (manifest["item_count"] + 1, dim)
                or len(self.user_ids) != len(self.users) or len(self.history) != len(self.users)
                or len(self.item_ids) != len(self.items)
                or self.items.dtype != np.float32 or self.users.dtype != np.float32):
            raise ValueError("Snapshot dimensions or dtype do not match its metadata")
        self.index = None
        if method != "matmul":
            # An old index must never be used with different movie vectors.
            digest = hashlib.sha256(self.items).hexdigest()
            self.index_path = self.snapshot / f"{method}-{digest}.faiss"

    def build(self):
        if self.method == "matmul":
            raise ValueError("Matmul uses the item matrix directly")
        dim = self.items.shape[1]
        if self.method == "flat":
            index = faiss.IndexFlatIP(dim)
        else:
            index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 100
            index.hnsw.efSearch = 64
        index.add(self.items[1:])  # FAISS label 0 represents internal movie row 1.
        with tempfile.TemporaryDirectory(dir=self.snapshot) as temp:
            path = Path(temp) / "index"
            faiss.write_index(index, str(path))
            os.replace(path, self.index_path)
        self.index = index

    def load(self):
        if self.method == "matmul":
            return
        if not self.index_path.is_file():
            raise FileNotFoundError(f"Build the {self.method} index for this snapshot first")
        index = faiss.read_index(str(self.index_path))
        if (index.ntotal != len(self.items) - 1 or index.d != self.items.shape[1]
                or index.metric_type != faiss.METRIC_INNER_PRODUCT):
            raise ValueError("FAISS index is incompatible with this snapshot")
        self.index = index

    def _exact(self, vector, seen, k):
        scores = self.items[1:] @ vector
        for row in seen:
            scores[row - 1] = -np.inf
        cutoff = np.partition(scores, len(scores) - k)[-k]
        above = np.flatnonzero(scores > cutoff)
        tied = np.flatnonzero(scores == cutoff)[:k - len(above)]
        selected = np.concatenate((above, tied))
        labels = selected[np.argsort(-scores[selected], kind="stable")]
        return [(int(label + 1), float(scores[label])) for label in labels]

    def search(self, user_id, k=10):
        """Return (raw item ID, inner product), excluding padding and training history."""
        if k < 1:
            raise ValueError("k must be positive")
        uid = self.rows[user_id]
        seen = set(self.history[uid])
        total = len(self.items) - 1
        k = min(k, total - len(seen))
        if k == 0:
            return []
        vector = self.users[uid]
        if self.method == "matmul":
            hits = self._exact(vector, seen, k)
        else:
            if self.index is None:
                raise RuntimeError("Call load() or build() before searching")
            fetch = min(total, max(2 * k, k + 1))
            while True:
                scores, labels = self.index.search(vector[None, :], fetch)
                hits = [(int(i) + 1, float(s)) for i, s in zip(labels[0], scores[0])
                        if i >= 0 and int(i) + 1 not in seen]
                hits.sort(key=lambda hit: (-hit[1], hit[0]))
                if len(hits) >= k:
                    # FlatIP can return an arbitrary subset at a tied boundary.
                    if self.method == "hnsw" or fetch == total or hits[k - 1][1] > scores[0, -1]:
                        hits = hits[:k]
                        break
                if fetch == total:
                    hits = self._exact(vector, seen, k)
                    break
                fetch = min(total, 2 * fetch)
        return [(self.item_ids[row], score) for row, score in hits]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "search"))
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--method", choices=("flat", "hnsw", "matmul"), default="flat")
    parser.add_argument("--user", help="Original user token from the dataset")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    retrieval = Retrieval(args.snapshot, args.method)
    if args.action == "build":
        if args.method == "matmul":
            parser.error("Matmul needs no index")
        retrieval.build()
        print(retrieval.index_path)
    else:
        if args.user not in retrieval.rows:
            parser.error("Provide a known raw user ID with --user")
        if args.k < 1:
            parser.error("--k must be positive")
        retrieval.load()
        print(json.dumps(retrieval.search(args.user, args.k), ensure_ascii=False))


if __name__ == "__main__":
    main()
