"""
train.py — Full TruthLens training pipeline.

Steps:
    1. Load LIAR dataset → DataFrame (text, label)
    2. Generate BERT sentence embeddings (or load from cache)
    3. Build article similarity graph
    4. Train 2-layer GCN in semi-supervised mode (only 20% of nodes labeled)
    5. Extract 64-dim GCN node embeddings
    6. Train RBF-kernel SVM on the 64-dim embeddings
    7. Save GCN model + SVM model to disk
    8. Generate PCA visualisation
"""

import os
import sys
import random
import numpy as np
import torch
import pickle

# ── reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

sys.path.insert(0, ROOT)

from data.loader import load_all_splits
from embeddings.embed import get_embeddings
from graph.build_graph import build_similarity_graph
from models.gnn import GNNTrainer
from models.svm_classifier import SVMClassifier
from reduction.pca_viz import plot_pca

# ── hyper-parameters ──────────────────────────────────────────────────────────
LABELED_FRACTION = 0.20   # fraction of nodes treated as labeled during GNN training
GNN_EPOCHS = 50
GNN_LR = 0.01
GNN_HIDDEN = 128
GNN_OUTPUT = 64
GNN_DROPOUT = 0.3
SVM_C = 1.0

GNN_SAVE_PATH = os.path.join(DATA_DIR, "gnn_model.pt")
TRAIN_IDX_PATH = os.path.join(DATA_DIR, "train_idx.npy")


def make_labeled_mask(n: int, fraction: float, labels: np.ndarray) -> torch.Tensor:
    """
    Create a boolean mask where `fraction` of nodes are considered labeled.
    Stratify by class so both real and fake are represented equally.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    mask = np.zeros(n, dtype=bool)

    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        k = max(1, int(len(cls_idx) * fraction))
        chosen = rng.choice(cls_idx, size=k, replace=False)
        mask[chosen] = True

    print(f"[train] Labeled nodes: {mask.sum()} / {n} ({mask.mean()*100:.1f}%)")
    return torch.tensor(mask, dtype=torch.bool)


def main():
    # ── 1. Load data ─────────────────────────────────────────────────────────
    df = load_all_splits()
    texts = df["text"].tolist()
    labels = df["label"].values  # shape (N,)
    n = len(texts)
    print(f"[train] Total samples: {n}")

    # ── 2. BERT embeddings ────────────────────────────────────────────────────
    embeddings = get_embeddings(texts)   # (N, 384)

    # ── 3. PCA visualisation (generated early, before GNN) ───────────────────
    print("[train] Generating PCA plot...")
    plot_pca(embeddings, labels)

    # ── 4. Build similarity graph ─────────────────────────────────────────────
    data = build_similarity_graph(embeddings, labels)

    # ── 5. Semi-supervised mask ───────────────────────────────────────────────
    labeled_mask = make_labeled_mask(n, LABELED_FRACTION, labels)

    # ── 6. Train GCN ─────────────────────────────────────────────────────────
    trainer = GNNTrainer(
        input_dim=embeddings.shape[1],
        hidden_dim=GNN_HIDDEN,
        output_dim=GNN_OUTPUT,
        dropout=GNN_DROPOUT,
        lr=GNN_LR,
    )
    losses = trainer.train(data, labeled_mask, num_epochs=GNN_EPOCHS)

    # Save GCN weights
    torch.save(trainer.model.state_dict(), GNN_SAVE_PATH)
    print(f"[train] GCN saved to {GNN_SAVE_PATH}")

    # ── 7. Extract GCN embeddings ─────────────────────────────────────────────
    gnn_embeddings = trainer.get_embeddings(data).numpy()  # (N, 64)
    np.save(os.path.join(DATA_DIR, "gnn_embeddings.npy"), gnn_embeddings)

    # ── 8. Train-test split for SVM ───────────────────────────────────────────
    from sklearn.model_selection import train_test_split

    idx = np.arange(n)
    idx_train, idx_test = train_test_split(
        idx, test_size=0.2, random_state=RANDOM_SEED, stratify=labels
    )
    np.save(TRAIN_IDX_PATH, idx_train)
    np.save(os.path.join(DATA_DIR, "test_idx.npy"), idx_test)

    X_train = gnn_embeddings[idx_train]
    y_train = labels[idx_train]

    # ── 9. Train SVM ──────────────────────────────────────────────────────────
    svm = SVMClassifier(C=SVM_C)
    svm.fit(X_train, y_train)
    svm.save()

    # Quick train-set evaluation
    print("\n[train] ── Train-set evaluation ──")
    svm.evaluate(X_train, y_train)

    print("\n[train] ✅ Training complete! Run evaluate.py for test-set metrics.")
    print("[train]    Launch the app with:  python app/gradio_app.py")


if __name__ == "__main__":
    main()
