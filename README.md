# RecGCL

<p align="center">
  <img src="./recgcl-logo.png" alt="RecGCL logo with teal and purple node clusters" width="720">
</p>

**Contrastive Learning for Recommendation with Semantic Neighbors and Global Structures**  
KaiWun Chen · M.S. thesis, Computer Science and Information Engineering, National Chung Cheng University · 2025

RecGCL ranks items from implicit feedback such as clicks and purchases. A click can be accidental, and a user with few interactions gives a graph recommender little evidence to work with. A low-rank view of the interaction graph captures shared preferences and can dampen isolated clicks. It can also miss preferences outside the dominant patterns. RecGCL adds cluster prototypes so users and items with few neighbors can learn from others with similar embeddings.

RecGCL achieved the highest Recall@10 among the seven models on all three sparse datasets in the thesis. The largest gain was on **Amazon Toys and Games**, where Recall@10 rose from **0.0297 to 0.0494 (+66.3%)**. XSimGCL led on the denser MovieLens 1M dataset.

[Try RecGCL on MovieLens 1M with a CPU](#quick-start-cpu)

## Implementation

[RecBole](https://github.com/RUCAIBox/RecBole) provides interaction data loading, sampling, BPR loss, and ranking metrics. [RecBole-GNN](https://github.com/RUCAIBox/RecBole-GNN) provides the graph dataset, `GeneralGraphRecommender` interface, and LightGCN propagation layer. The thesis implementation extends these frameworks in the model, training loop, and evaluation pipeline.

| Component | What the code does |
| --- | --- |
| [Graph encoder and global view](recbole_gnn/model/general_recommender/recgcl.py) | Averages LightGCN embeddings across layers for ranking. Following LightGCL, it factors the degree-normalized training interaction matrix once with `torch.svd_lowrank` and applies the factors directly to construct global views. |
| [Semantic prototypes and embedding losses](recbole_gnn/model/general_recommender/recgcl.py#L135) | Adapts NCL’s prototype objective. FAISS clusters user and item embeddings separately. Each node is contrasted against the centroids of its own type. Alignment brings observed user–item pairs together, and uniformity spreads user embeddings within a minibatch. |
| [Training schedule](recbole_gnn/trainer.py#L224) | `RecGCLTrainer` refreshes cluster assignments every `m_step` epochs. During warm-up it optimizes regularized BPR and the global contrastive loss. After warm-up it adds the prototype, alignment, and uniformity terms. Warm-up validation scores are logged. Only full-objective epochs compete for the best checkpoint and count toward early stopping. A run scheduled entirely within warm-up returns its final epoch. |
| [Full-sort prediction](recbole_gnn/model/general_recommender/recgcl.py#L252) | Caches user and item embeddings across evaluation batches and scores each batch of users against the item catalog with one matrix multiplication. |

## Thesis results

The evaluation used a random 80/10/10 train/validation/test split within each user and full-catalog ranking. Table 4.2 compares NGCF, LightGCN, SGL, XSimGCL, LightGCL, and NCL. The table below gives test scores and the relative change in Recall@10 against the best baseline on each dataset.

| Dataset and run log | RecGCL Recall@10 | Best baseline Recall@10 | Relative change | RecGCL NDCG@10 |
| --- | ---: | --- | ---: | ---: |
| [Amazon Appliances](log/RecGCL/RecGCL-Amazon_Appliances.log) | 0.2311 | 0.1919 (SGL) | +20.4% | 0.2081 |
| [Amazon Toys and Games](log/RecGCL/RecGCL-Amazon_Toys_and_Games-May.log) | 0.0494 | 0.0297 (LightGCN) | +66.3% | 0.0300 |
| [Yelp2018](log/RecGCL/RecGCL-yelp2018.log) | 0.0448 | 0.0287 (LightGCN) | +56.1% | 0.0240 |
| [MovieLens 1M](log/RecGCL/RecGCL-ml-1m.log) | 0.1849 | 0.1981 (XSimGCL) | −6.7% | 0.2838 |

The four linked logs print `NCL` as the model name. Their final test scores match the RecGCL column in the thesis. The table preserves the archived results. This checkout disables LightGCL edge dropout and NGCF message dropout during evaluation, so fresh baseline scores can differ. The model registered in this checkout is `RecGCL`. [Baseline and experiment logs](log/)

Two further experiments examine who benefits and how the model responds to noisy feedback.

- **User activity.** On Amazon Appliances, the top 10% of evaluated users by interaction count reached Recall@10 of 0.1252, compared with 0.0968 for the best baseline (LightGCL). The remaining 90% reached 0.2429, compared with 0.2037 for SGL. [Group evaluator](evaluator/evaluator.py) · [Group results](log/RecGCL/RecGCL_head%3D0.1-Amazon_Appliances.log)
- **Simulated misclicks.** Pass `--noise=True` to add one distinct, previously unobserved user–item pair per 100 original interactions, counted across the dataset before splitting. This adds 10,002 pairs on MovieLens 1M and 6,027 on Amazon Appliances. The archived misclick runs used per-user intervals and recorded 47,316 and 5,038 pairs, respectively. The trainer reports the mean squared Euclidean distance between the embeddings in each misclick pair (Equation 4.5). The archived logs report mean Euclidean distance. [Noise injection](recbole_gnn/quick_start.py) · [Distance calculation](trainer/trainer.py#L644)

## Run on MovieLens 1M

The repository includes [MovieLens 1M](dataset/ml-1m/) and [Amazon Appliances](dataset/Amazon_Appliances/).

### Quick start (CPU)

This example trains RecGCL on all 1,000,209 MovieLens interactions and evaluates the saved model against the full item catalog. It was tested on x86-64 Linux with Python 3.10, PyTorch 2.5.1+cpu and FAISS CPU 1.9.0.post1. This FAISS build runs K-means on the CPU when no GPU is available.

Start in a fresh clone and create a Python 3.10 environment.

```bash
git clone https://github.com/kevin14823/RecGCL.git
cd RecGCL
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip 'setuptools<81'
python -m pip install 'torch==2.5.1+cpu' --index-url https://download.pytorch.org/whl/cpu
```

The runner imports its trainer and evaluator from RecBole. Copy the project's versions into a fresh RecBole v1.2.1 checkout before installing it. The PyG wheel index below supplies the CPU extensions for PyTorch 2.5.x.

```bash
git clone --depth 1 --branch v1.2.1 https://github.com/RUCAIBox/RecBole.git ../RecBole-recgcl
cp trainer/*.py ../RecBole-recgcl/recbole/trainer/
cp evaluator/*.py ../RecBole-recgcl/recbole/evaluator/
python -m pip install -e ../RecBole-recgcl \
  'torch-geometric==2.6.1' 'faiss-cpu==1.9.0.post1' \
  'numpy==1.26.4' 'scipy==1.13.1' 'pandas==2.3.3' 'scikit-learn==1.7.2'
python -m pip install --only-binary=:all: \
  --find-links 'https://data.pyg.org/whl/torch-2.5.0+cpu.html' \
  'torch-scatter==2.1.2+pt25cpu' 'torch-sparse==0.6.18+pt25cpu'
```

Run two epochs with one warm-up epoch. The flags below select the CPU, enable sparse graph propagation and set the training batch size to 2,048. For the default schedule of up to 100 epochs with 20 warm-up epochs, omit `--epochs=2` and `--warm_up_step=1`.

```bash
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
python -u run_recbole_gnn.py -m RecGCL -d ml-1m \
  --config_files 'properties/overall.yaml recbole_gnn/properties/model/RecGCL.yaml' \
  --epochs=2 --warm_up_step=1 --use_gpu=False --enable_sparse=True --train_batch_size=2048
```

Look for `Running E-step !` when FAISS refreshes the clusters. Epoch 0 reports two loss terms (regularized BPR and global contrastive loss). Epoch 1 also reports `train_loss3`, which combines the prototype, alignment and uniformity terms. After validation, the runner reloads the best checkpoint and prints `test result`. The two-epoch CPU run reached Recall@20 of 0.1196 and NDCG@20 of 0.1299. [Full run log and package versions](log/RecGCL/RecGCL-ml-1m-cpu-2epochs.txt)

### Run with CUDA

Use a Linux environment with Python 3.10, CUDA-enabled PyTorch 2.5.x, PyTorch Geometric with matching `torch-scatter` and `torch-sparse` extensions, and GPU-enabled FAISS. The clustering code requests `gpu=True`. [PyG installation](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html) · [FAISS installation](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md)

The runner imports its base trainer and evaluator through the `recbole` package. From the RecGCL repository root, apply the project’s modules to a fresh RecBole checkout and install that checkout in the active environment.

```bash
git clone --depth 1 --branch v1.2.1 https://github.com/RUCAIBox/RecBole.git ../RecBole-recgcl
cp trainer/*.py ../RecBole-recgcl/recbole/trainer/
cp evaluator/*.py ../RecBole-recgcl/recbole/evaluator/
python -m pip install 'numpy<2' 'pandas<3' -e ../RecBole-recgcl
```

This two-epoch example exercises both training phases on the bundled data. The first epoch uses the warm-up objective. In the second, `train_loss3` appears in the log for the combined prototype, alignment, and uniformity terms.

```bash
python run_recbole_gnn.py -m RecGCL -d ml-1m \
  --config_files 'properties/overall.yaml recbole_gnn/properties/model/RecGCL.yaml' \
  --epochs=2 --warm_up_step=1
```

With `--divide=True`, the evaluator ranks users by their training interaction counts and keeps their group fixed for validation and test. The default head group is the most active 10% (`--HT_ratio=0.1`), with ties broken by internal user ID. Early stopping uses overall `ndcg@10` by default. Set `--valid_metric=head/ndcg@10` or `--valid_metric=tail/ndcg@10` to select a checkpoint for that group. The group scores reported above come from the archived evaluation protocol.

RecGCL uses squared L2 embedding regularization by default (`require_pow: True`). Pass `--require_pow=False` to use the unsquared regularizer used by earlier versions, which ignored this flag.

Omit the two command-line overrides above to use the RecGCL defaults of up to 100 training epochs with a 20-epoch warm-up. To change the limit for a single run, pass an option such as `--epochs=150`. Validation can stop training earlier, after warm-up. `NCLTrainer` uses the same checkpoint-selection rule: warm-up scores are logged, but only epochs that include the prototype loss count toward model selection and early stopping. Runs scheduled entirely within warm-up return their final epoch. The archived MovieLens run used up to 300 epochs, a 20-epoch warm-up, evaluation every 10 epochs, and 1,000 clusters. [Model settings](recbole_gnn/properties/model/RecGCL.yaml) · [MovieLens run configuration](log/RecGCL/RecGCL-ml-1m.log)
