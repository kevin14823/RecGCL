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

Search defaults to exact FlatIP. Use `--method hnsw` for approximate retrieval or `--method matmul` for the NumPy reference. Inputs and results use the dataset's original string IDs. The search removes training history, requests more candidates when necessary and returns at most the available unseen catalog. Scores are unnormalized inner products. Direct retrieval requires a known user. The HTTP API also handles cold users.

The benchmark uses the same queries and history filter for all three methods. Recall is the mean fraction of exact top-k item IDs recovered per user with at least one eligible item. It measures retrieval agreement. Latency includes filtering, ID conversion and any candidate expansion, with one CPU thread and warmed indexes. Index loading and construction are excluded from reported query latency. Tied scores at the cutoff can yield equally scoring alternatives.

## Serve recommendations over HTTP

From the repository root, use Python 3.10+ and a snapshot with its Phase 2 index. The API loads the vectors and index once per worker at startup. You can run it in a separate environment from training.

```sh
python -m pip install -r serving/requirements-api.txt
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs> to try a query, or visit <http://127.0.0.1:8000/recommend?user_id=1&k=10> for JSON. Replace `1` with a user ID from the snapshot. On Windows CMD, set `RECGCL_SNAPSHOT` with `set "RECGCL_SNAPSHOT=C:\path\to\snapshot"` before starting the server. The default directory is `artifacts/ml-1m-v1`. Set `RECGCL_METHOD=hnsw` to use a prebuilt HNSW index. The default is `flat`.

`GET /recommend` accepts an original string `user_id` and an optional integer `k` (1–100, default 10). The JSON response contains the user ID, the serving `strategy`, and an ordered `recommendations` array of original item IDs and scores. With `strategy="recgcl"`, the score is the user–item inner product. A user who has already interacted with every item receives an empty list. Invalid parameters return HTTP 422. A missing snapshot or required index prevents startup.

For a new user ID or a mapped user with no training history, the API returns HTTP 200 with `strategy="popularity"`. The score is the number of distinct training users who interacted with that item. Each worker computes this ranking once when loading the snapshot. Ties follow internal item row order. Only items with observed training interactions qualify, so a small catalog may yield fewer than `k` results. Try `/recommend?user_id=new-viewer&k=3` on a MovieLens snapshot.

## Diversify the personalized list

Compare `/recommend?user_id=1&k=10` with `/recommend?user_id=1&k=10&mmr_lambda=0.5`.
For a user with training history, the latter retrieves 50 unseen candidates and returns 10 in greedy maximal marginal relevance (MMR) order. The pool size is `max(50, k)`, limited by the eligible catalog. Cold users keep the popularity ranking.

The first pick is the best retrieved item. For each following pick, maximize
`lambda * relevance - (1 - lambda) * max_similarity_to_selected`.
Relevance is the original inner product scaled to [0, 1] within the pool (zero for tied constant scores). Similarity is item-embedding cosine mapped from [-1, 1] to [0, 1]; a zero vector has cosine zero. Ties preserve retrieval order. A smaller weight favors diversity; omitting the parameter or setting it to 1 preserves the original retrieval. For a reranked response, `strategy` is `recgcl_mmr` and each `score` is still the original RecGCL inner product, so scores can appear out of descending order.

## Benchmark quality and serving speed

Use the training environment to create a fresh evaluation export. The optional test label file is for offline scoring. The API never reads it.

```sh
python -m serving.export_embeddings --checkpoint "saved/RecGCL-example.pth" --dataset-dir "dataset/ml-1m" --output "artifacts/ml-1m-eval" --include-test
python -m serving.retrieval build artifacts/ml-1m-eval --method flat
python -m serving.benchmark_quality artifacts/ml-1m-eval --k 10 --weights 1 .75 .5 .25 0
```

The exporter rebuilds the checkpoint's data split and saves distinct test items per internal user row, excluding any injected misclicks. The quality benchmark evaluates warm users with at least one eligible test item. It applies the live service's training-history filter to both candidates and targets. Validation interactions stay eligible. Recall and binary NDCG are averaged over users. ILD averages pairwise item-vector cosine distance within each list and then across users with at least two results. These metrics describe personalized serving with a fixed training snapshot. Use validation data for selecting a deployment weight.

A two-epoch MovieLens 1M subset checkpoint (30,000 interactions, 202 users, 2,845 items, noise off) yielded 2,912 eligible test pairs. All five settings used the same exact FlatIP candidate pool. The first row reports the original ordering. These are engineering benchmark results for this subset.

| MMR weight | Recall@10 | NDCG@10 | ILD@10 |
| ---: | ---: | ---: | ---: |
| 1.00 | 0.065588 | 0.103230 | 0.108545 |
| 0.75 | 0.064070 | 0.102805 | 0.110027 |
| 0.50 | 0.063307 | 0.101628 | 0.112063 |
| 0.25 | 0.064958 | 0.102400 | 0.126411 |
| 0.00 | 0.041573 | 0.066515 | 0.221476 |

For HTTP timings, start one Uvicorn worker as described above, pointing `RECGCL_SNAPSHOT` at the benchmark export. Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` before starting the server to reproduce the thread limits. In a second terminal run:

```sh
python -m serving.benchmark_http artifacts/ml-1m-eval --clients 1 4 8 --requests 600
python -m serving.benchmark_http artifacts/ml-1m-eval --clients 1 4 8 --requests 600 --weight .5
```

Each run uses the same seeded warm-user workload. Each client reuses one warmed loopback HTTP connection with one request in flight. QPS is completed requests divided by wall time. Latency includes the local HTTP round trip and JSON decoding. One run on the subset above at four clients measured 2,566 QPS and 2.22 ms P95 for the original ordering, and 1,523 QPS and 3.62 ms P95 with MMR weight 0.5. Timings depend on hardware and load. To measure ANN agreement and in-process latency separately, build the HNSW index and run `serving.benchmark_retrieval` as shown above (requires `threadpoolctl`).


## Run the serving test suite

From the repository root, use a fresh Python 3.10+ environment. On Windows CMD:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r serving/requirements-test.txt
python -m unittest discover -s serving -t . -v
```

On Linux or macOS use `source .venv/bin/activate` for the activation step. Discovery includes the retrieval, API, MMR, metric and end-to-end tests. The end-to-end case creates a tiny deterministic snapshot in a temporary directory, builds FlatIP and HNSW through the CLI, then queries the running HTTP API on a free loopback port. Expected item IDs and scores are derived from the fixture's two-dimensional vectors. The suite runs on CPU with no checkpoint, dataset download or running service required.

## Run the API with Docker

From the repository root, build the CPU image. Docker Desktop on Windows should use Linux containers.

```sh
docker build -t recgcl-api:local serving
```

Mount a Phase 1 snapshot containing the matching Phase 2 FlatIP index. The following command works in **Windows CMD**. Change the source directory if your export is elsewhere.

```bat
docker run --rm --name recgcl-api -p 127.0.0.1:8000:8000 --mount "type=bind,source=%cd%\artifacts\ml-1m-v1,target=/snapshot,readonly" recgcl-api:local
```

On Linux or macOS:

```sh
docker run --rm --name recgcl-api -p 127.0.0.1:8000:8000 --mount "type=bind,source=$PWD/artifacts/ml-1m-v1,target=/snapshot,readonly" recgcl-api:local
```

Open <http://127.0.0.1:8000/docs> to query the service. For example, `/recommend?user_id=1&k=10` returns ten results if the catalog has enough unseen items. Add `-e RECGCL_METHOD=hnsw` before the image name to use an existing HNSW index. On Linux, the mounted directory and its files must be readable by UID 10001. Stop the service with Ctrl+C.

The image contains only the serving code and API dependencies. It loads the snapshot once at startup. To serve another trained model, restart the container with the new export mounted at the same path. A missing or stale index fails startup and the error appears in the container log.
