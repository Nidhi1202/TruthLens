"""
pca_viz.py — PCA dimensionality reduction and 2D visualisation.

Reduces 384-dim BERT embeddings to 2 dimensions with PCA so we can see
whether real and fake articles form visually distinct clusters.
The plot is saved as pca_plot.png and also displayed in the Gradio app.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

RANDOM_SEED = 42
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PCA_PLOT_PATH = os.path.join(OUTPUT_DIR, "pca_plot.png")

# Subsample large datasets to keep the scatter plot readable
MAX_PLOT_POINTS = 2000


def run_pca(embeddings: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, PCA]:
    """
    Fit PCA on embeddings and return the 2D projection plus the fitted model.

    Args:
        embeddings:   Array of shape (N, D).
        n_components: Number of principal components to keep.

    Returns:
        Tuple of (projected array of shape (N, n_components), fitted PCA object).
    """
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    projected = pca.fit_transform(embeddings)
    explained = pca.explained_variance_ratio_.sum() * 100
    print(f"[PCA] Explained variance with {n_components} components: {explained:.1f}%")
    return projected, pca


def plot_pca(
    embeddings: np.ndarray,
    labels: np.ndarray,
    save_path: str = PCA_PLOT_PATH,
) -> str:
    """
    Run PCA and create a 2D scatter plot coloured by real/fake label.

    Args:
        embeddings: Array of shape (N, D) — BERT embeddings.
        labels:     Integer array of shape (N,) — 0=real, 1=fake.
        save_path:  Where to write the PNG file.

    Returns:
        Path to the saved PNG.
    """
    projected, pca = run_pca(embeddings)

    # Subsample for visual clarity
    n = len(projected)
    if n > MAX_PLOT_POINTS:
        rng = np.random.default_rng(RANDOM_SEED)
        idx = rng.choice(n, MAX_PLOT_POINTS, replace=False)
        projected = projected[idx]
        labels = labels[idx]

    fig, ax = plt.subplots(figsize=(9, 7))
    palette = {0: "#2196F3", 1: "#F44336"}  # blue=real, red=fake
    label_names = {0: "Real", 1: "Fake"}

    for cls, color in palette.items():
        mask = labels == cls
        ax.scatter(
            projected[mask, 0],
            projected[mask, 1],
            c=color,
            label=label_names[cls],
            alpha=0.55,
            s=18,
            edgecolors="none",
        )

    explained = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC 1 ({explained[0]:.1f}% var)", fontsize=12)
    ax.set_ylabel(f"PC 2 ({explained[1]:.1f}% var)", fontsize=12)
    ax.set_title("TruthLens — PCA of BERT Embeddings", fontsize=14, fontweight="bold")
    ax.legend(title="Label", fontsize=11)
    sns.despine(ax=ax)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[PCA] Plot saved to {save_path}")
    return save_path
