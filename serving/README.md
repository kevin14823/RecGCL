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
