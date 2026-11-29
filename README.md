# RecGCL

<p align="center">
  <img src="./recgcl-logo.png" alt="RecGCL logo with teal and purple node clusters" width="720">
</p>

**Contrastive Learning for Recommendation with Semantic Neighbors and Global Structures**  
KaiWun Chen · M.S. thesis, Computer Science and Information Engineering, National Chung Cheng University · 2025

RecGCL ranks items from implicit feedback such as clicks and purchases. A click can be accidental, and a user with few interactions gives a graph recommender little evidence to work with. A low-rank view of the interaction graph captures shared preferences and can dampen isolated clicks. It can also miss preferences outside the dominant patterns. RecGCL adds cluster prototypes so users and items with few neighbors can learn from others with similar embeddings.

RecGCL achieved the highest Recall@10 among the seven models on all three sparse datasets in the thesis. The largest gain was on **Amazon Toys and Games**, where Recall@10 rose from **0.0297 to 0.0494 (+66.3%)**. XSimGCL led on the denser MovieLens 1M dataset.

## Implementation

[RecBole](https://github.com/RUCAIBox/RecBole) provides interaction data loading, sampling, BPR loss, and ranking metrics. [RecBole-GNN](https://github.com/RUCAIBox/RecBole-GNN) provides the graph dataset, `GeneralGraphRecommender` interface, and LightGCN propagation layer. The thesis implementation extends these frameworks in the model, training loop, and evaluation pipeline.

| Component | What the code does |
| --- | --- |
| [Graph encoder and global view](recbole_gnn/model/general_recommender/recgcl.py) | Averages LightGCN embeddings across layers for ranking. Following LightGCL, it factors the degree-normalized training interaction matrix once with `torch.svd_lowrank` and applies the factors directly to construct global views. |
| [Semantic prototypes and embedding losses](recbole_gnn/model/general_recommender/recgcl.py#L135) | Adapts NCL’s prototype objective. FAISS clusters user and item embeddings separately. Each node is contrasted against the centroids of its own type. Alignment brings observed user–item pairs together, and uniformity spreads user embeddings within a minibatch. |
| [Training schedule](recbole_gnn/trainer.py#L204) | `RecGCLTrainer` refreshes cluster assignments every `m_step` epochs. During warm-up it optimizes regularized BPR and the global contrastive loss. After warm-up it adds the prototype, alignment, and uniformity terms. |
| [Full-sort prediction](recbole_gnn/model/general_recommender/recgcl.py#L252) | Caches user and item embeddings across evaluation batches and scores each batch of users against the item catalog with one matrix multiplication. |

## Thesis results

The evaluation used a random 80/10/10 train/validation/test split within each user and full-catalog ranking. Table 4.2 compares NGCF, LightGCN, SGL, XSimGCL, LightGCL, and NCL. The table below gives test scores and the relative change in Recall@10 against the best baseline on each dataset.

| Dataset and run log | RecGCL Recall@10 | Best baseline Recall@10 | Relative change | RecGCL NDCG@10 |
| --- | ---: | --- | ---: | ---: |
| [Amazon Appliances](log/RecGCL/RecGCL-Amazon_Appliances.log) | 0.2311 | 0.1919 (SGL) | +20.4% | 0.2081 |
| [Amazon Toys and Games](log/RecGCL/RecGCL-Amazon_Toys_and_Games-May.log) | 0.0494 | 0.0297 (LightGCN) | +66.3% | 0.0300 |
| [Yelp2018](log/RecGCL/RecGCL-yelp2018.log) | 0.0448 | 0.0287 (LightGCN) | +56.1% | 0.0240 |
| [MovieLens 1M](log/RecGCL/RecGCL-ml-1m.log) | 0.1849 | 0.1981 (XSimGCL) | −6.7% | 0.2838 |

The four linked logs print `NCL` as the model name. Their final test scores match the RecGCL column in the thesis. The model registered in this checkout is `RecGCL`. [Baseline and experiment logs](log/)

Two further experiments examine who benefits and how the model responds to noisy feedback.

- **User activity.** On Amazon Appliances, the top 10% of evaluated users by interaction count reached Recall@10 of 0.1252, compared with 0.0968 for the best baseline (LightGCL). The remaining 90% reached 0.2429, compared with 0.2037 for SGL. [Group evaluator](evaluator/evaluator.py) · [Group results](log/RecGCL/RecGCL_head%3D0.1-Amazon_Appliances.log)
- **Simulated misclicks.** The experiment injects previously unobserved user–item pairs before splitting the data. It tracks how far apart those pairs land in embedding space. The checked-in trainer logs mean Euclidean distance, while Equation 4.5 in the thesis specifies mean squared distance. [Noise injection](recbole_gnn/quick_start.py) · [Distance calculation](trainer/trainer.py#L644)

## Run on MovieLens 1M

The repository includes [MovieLens 1M](dataset/ml-1m/) and [Amazon Appliances](dataset/Amazon_Appliances/). For the example below, use a Linux environment with Python 3.10, CUDA-enabled PyTorch 2.5.x, PyTorch Geometric with matching `torch-scatter` and `torch-sparse` extensions, and GPU-enabled FAISS. The clustering code requests `gpu=True`. [PyG installation](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html) · [FAISS installation](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md)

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

Omit the two command-line overrides above to use the RecGCL defaults of up to 100 training epochs with a 20-epoch warm-up. To change the limit for a single run, pass an option such as `--epochs=150`. Validation can stop training earlier. The archived MovieLens run used up to 300 epochs, a 20-epoch warm-up, evaluation every 10 epochs, and 1,000 clusters. [Model settings](recbole_gnn/properties/model/RecGCL.yaml) · [MovieLens run configuration](log/RecGCL/RecGCL-ml-1m.log)
