# Export RecGCL ranking embeddings

From the repository root, activate the same training environment and use the checkpoint printed after `Loading model structure and parameters from` in the run log. Replace the example filename with your own trusted checkpoint.

```sh
python -m serving.export_embeddings --checkpoint "saved/RecGCL-example.pth" --dataset-dir "dataset/ml-1m" --output "artifacts/ml-1m-v1"
```

Use the original interaction and feature files, including their row order. The exporter reconstructs the training split using the saved configuration and seed, runs the graph encoder on CPU, and checks both embedding matrices against the checkpoint's full-sort validation cache. The original dataset and ID tokens must come from the same run. Older files without a validation cache require a new checkpoint saved after full-sort validation.

| File | How to use it |
| --- | --- |
| `user_embeddings.npy`, `item_embeddings.npy` | Raw final ranking vectors. Score item `i` for user `u` with `users[u] @ items[i]`. |
| `id_mapping.json` | The `users` and `items` lists map internal row numbers to original string IDs. Row zero is reserved for padding and maps to JSON null. |
| `user_history.json` | Indexed by internal user row. Each entry lists distinct internal item IDs from training, including training misclicks when enabled. Exclude these items and row zero for unseen-item recommendations. |
| `manifest.json` | Dataset, checkpoint filename, zero-based epoch, matrix dimensions, verification count and scoring convention. |

Before publishing the directory, the exporter reopens the saved files and compares scores across the entire catalog and filtered top-10 rankings for up to 16 users against the checkpoint. Numerical ties within tolerance are accepted. The filter uses training history, so it can differ from a test evaluator that also masks validation interactions. Run each export into a new directory.

## Retrieve unseen movies

Run from the repository root with the environment used for export. Build each index once per snapshot.

```sh
python -m serving.retrieval build artifacts/ml-1m-v1 --method flat
python -m serving.retrieval build artifacts/ml-1m-v1 --method hnsw
python -m serving.retrieval search artifacts/ml-1m-v1 --user 1 --k 10
python -m serving.benchmark_retrieval artifacts/ml-1m-v1
```

Search defaults to exact FlatIP. Use `--method hnsw` for approximate retrieval or `--method matmul` for the NumPy reference. Inputs and results use the dataset's original string IDs. The search removes training history, requests more candidates when necessary and returns at most the available unseen catalog. Scores are unnormalized inner products. An unknown user raises a lookup error for the API layer to handle.

The benchmark uses the same queries and history filter for all three methods. Recall is the mean fraction of exact top-k item IDs recovered per user with at least one eligible item. It measures retrieval agreement. Latency includes filtering, ID conversion and any candidate expansion, with one CPU thread and warmed indexes. Index loading and construction are excluded from reported query latency. Tied scores at the cutoff can yield equally scoring alternatives.
