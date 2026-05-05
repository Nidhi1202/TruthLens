"""
evaluate.py — Evaluate the trained TruthLens models on the held-out test set.

Loads the saved GNN embeddings, SVM, and test indices, then prints:
    - Accuracy
    - Binary F1 score
    - Full classification report
    - Confusion matrix heatmap (saved as confusion_matrix.png)
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT)

from data.loader import load_all_splits
from models.svm_classifier import SVMClassifier

CM_SAVE_PATH = os.path.join(DATA_DIR, "confusion_matrix.png")


def plot_confusion_matrix(cm: np.ndarray, save_path: str = CM_SAVE_PATH):
    """
    Render a labelled confusion matrix heatmap and save it as a PNG.

    Args:
        cm:        2×2 confusion matrix array from sklearn.
        save_path: Output file path.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Real (pred)", "Fake (pred)"],
        yticklabels=["Real (true)", "Fake (true)"],
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title("TruthLens — Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[eval] Confusion matrix saved to {save_path}")


def main():
    # ── Load test data ────────────────────────────────────────────────────────
    df = load_all_splits()
    labels = df["label"].values

    gnn_emb_path = os.path.join(DATA_DIR, "gnn_embeddings.npy")
    test_idx_path = os.path.join(DATA_DIR, "test_idx.npy")

    if not os.path.exists(gnn_emb_path):
        print("[eval] ERROR: GNN embeddings not found. Run train.py first.")
        sys.exit(1)

    gnn_embeddings = np.load(gnn_emb_path)   # (N, 64)
    test_idx = np.load(test_idx_path)         # indices of test nodes

    X_test = gnn_embeddings[test_idx]
    y_test = labels[test_idx]

    # ── Load SVM ──────────────────────────────────────────────────────────────
    svm = SVMClassifier()
    svm.load()

    # ── Predict ───────────────────────────────────────────────────────────────
    y_pred = svm.predict(X_test)

    # ── Metrics ───────────────────────────────────────────────────────────────
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="binary")
    report = classification_report(y_test, y_pred, target_names=["real", "fake"])
    cm = confusion_matrix(y_test, y_pred)

    print("\n══════════════════════════════════════")
    print("         TruthLens — Test Results      ")
    print("══════════════════════════════════════")
    print(f"  Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  F1 Score : {f1:.4f}")
    print("\nClassification Report:")
    print(report)

    # ── Confusion matrix plot ─────────────────────────────────────────────────
    plot_confusion_matrix(cm)


if __name__ == "__main__":
    main()
