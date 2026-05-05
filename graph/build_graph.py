"""
build_graph.py — Build a similarity graph between news articles.

Nodes = articles, edges = pairs whose cosine similarity exceeds a threshold.
Because embeddings are L2-normalised, cosine similarity equals the dot product.
Returns a torch_geometric Data object ready for GNN training.
"""

import numpy as np
import torch

try:
    from torch_geometric.data import Data
except ImportError:
    raise ImportError(
        "torch_geometric is not installed. Install it with:\n"
        "  pip install torch_geometric\n"
        "You may also need: pip install pyg_lib torch_scatter torch_sparse "
        "torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-<version>+cpu.html"
    )

# Edges are created between any two articles with cosine similarity above this value
SIMILARITY_THRESHOLD = 0.75

# To avoid O(N²) memory on large datasets, we process in chunks
CHUNK_SIZE = 512


def build_similarity_graph(
    embeddings: np.ndarray,
    labels: np.ndarray,
    threshold: float = SIMILARITY_THRESHOLD,
) -> "Data":
    """
    Build a torch_geometric graph from article embeddings.

    Embeddings should be L2-normalised so cosine similarity = dot product.
    We compute pairwise similarities in chunks to keep memory bounded.

    Args:
        embeddings: Float array of shape (N, D) — one row per article.
        labels:     Integer array of shape (N,) — 0=real, 1=fake, -1=unlabeled.
        threshold:  Cosine similarity cutoff for adding an edge.

    Returns:
        torch_geometric Data object with:
            - x          : node feature matrix (N, D)
            - edge_index : edge list (2, E)
            - y          : node labels (N,)
    """
    n = embeddings.shape[0]
    emb_tensor = torch.tensor(embeddings, dtype=torch.float32)

    print(f"[graph] Building similarity graph for {n} nodes (threshold={threshold})...")

    src_list, dst_list = [], []

    # Compute cosine similarity in chunks to avoid OOM on large datasets
    for i in range(0, n, CHUNK_SIZE):
        chunk = emb_tensor[i : i + CHUNK_SIZE]  # (chunk, D)
        # sim[j, k] = cosine_sim(chunk[j], emb[k])  — shape (chunk, N)
        sim = torch.mm(chunk, emb_tensor.T)

        # Find pairs above threshold (excluding self-loops)
        rows, cols = torch.where(sim > threshold)
        rows = rows + i  # shift row indices back to global index

        mask = rows != cols  # remove self-loops
        src_list.append(rows[mask])
        dst_list.append(cols[mask])

        if (i // CHUNK_SIZE) % 10 == 0:
            print(f"[graph]   processed {min(i + CHUNK_SIZE, n)}/{n} nodes...")

    src = torch.cat(src_list)
    dst = torch.cat(dst_list)
    edge_index = torch.stack([src, dst], dim=0)  # shape (2, E)

    # Deduplicate edges (the chunked approach may produce duplicates at boundaries)
    edge_index = torch.unique(edge_index, dim=1)

    label_tensor = torch.tensor(labels, dtype=torch.long)

    data = Data(x=emb_tensor, edge_index=edge_index, y=label_tensor)

    num_edges = edge_index.shape[1]
    print(f"[graph] Graph built: {n} nodes, {num_edges} edges")
    return data
