# TruthLens — Fake News Detection System

TruthLens is an end-to-end machine learning pipeline that classifies news articles as **real** or **fake** using a combination of BERT embeddings, Graph Neural Networks (GNN), and a Support Vector Machine (SVM).

---

## How It Works

```
News Article
    │
    ▼
BERT Embeddings (all-MiniLM-L6-v2, 384-dim)
    │
    ├──▶ PCA Visualisation (2D cluster plot)
    │
    ▼
Cosine Similarity Graph  ──▶  2-layer GCN  ──▶  64-dim node embeddings
                                                         │
                                                         ▼
                                                  RBF-kernel SVM
                                                         │
                                                         ▼
                                               REAL ✅ / FAKE 🚨
```

The GNN is trained in a **semi-supervised** fashion: only 20% of nodes have known labels. The graph structure propagates label information to the remaining 80% through neighbourhood aggregation.

---

## Dataset

[LIAR](https://huggingface.co/datasets/liar) — 12,836 short political statements, each with a 6-class veracity label, binarised as:

| Original labels | Binary |
|---|---|
| true, mostly-true, half-true | **Real (0)** |
| false, barely-true, pants-fire | **Fake (1)** |

---

## Project Structure

```
truthlens/
├── data/
│   └── loader.py          # Load & preprocess LIAR dataset
├── embeddings/
│   └── embed.py           # BERT sentence embeddings (cached)
├── graph/
│   └── build_graph.py     # Article similarity graph
├── models/
│   ├── gnn.py             # 2-layer GCN
│   └── svm_classifier.py  # RBF-SVM on GNN embeddings
├── reduction/
│   └── pca_viz.py         # PCA 2D scatter plot
├── adversarial/
│   └── attack.py          # Synonym-swap adversarial attack
├── app/
│   └── gradio_app.py      # Gradio web interface
├── train.py               # Training orchestrator
├── evaluate.py            # Test-set evaluation + confusion matrix
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install torch_geometric (CPU build — replace torch version as needed)
pip install torch_geometric
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
    -f https://data.pyg.org/whl/torch-2.2.0+cpu.html

# 4. Download NLTK data (for adversarial attack)
python -c "import nltk; nltk.download('wordnet'); nltk.download('punkt')"
```

---

## Training

Run the full pipeline from inside the `truthlens/` directory:

```bash
cd truthlens
python train.py
```

This will:
1. Download the LIAR dataset
2. Compute and cache BERT embeddings (`data/embeddings_cache.npy`)
3. Build the cosine-similarity graph
4. Train the GCN for 50 epochs (semi-supervised)
5. Train the SVM
6. Save all models to `data/`
7. Generate `data/pca_plot.png`

---

## Evaluation

```bash
python evaluate.py
```

Prints accuracy, F1 score, and saves `data/confusion_matrix.png`.

---

## Launch the Web App

```bash
python app/gradio_app.py
```

Open [http://localhost:7860](http://localhost:7860) in your browser.

Features:
- Paste any article or statement → get REAL/FAKE verdict + confidence
- View PCA cluster plot of the training data
- Run an adversarial synonym-swap attack to test model robustness

---

## Reproducibility

All random seeds are fixed to `42`. Results may vary slightly across platforms due to floating-point differences in PyTorch/scikit-learn.

---

## Tech Stack

| Component | Library |
|---|---|
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| GNN | `torch_geometric` (GCNConv) |
| Classifier | `scikit-learn` (SVC) |
| Dataset | `datasets` (HuggingFace LIAR) |
| Visualisation | `matplotlib`, `seaborn`, `sklearn` PCA |
| Adversarial | `nltk` WordNet synonyms |
| Web app | `gradio` |
