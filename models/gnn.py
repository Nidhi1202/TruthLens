"""
gnn.py — 2-layer Graph Convolutional Network (GCN) using torch_geometric.

The GNN takes node features (384-dim BERT embeddings) and propagates
information across the similarity graph to produce 64-dim node embeddings.
These embeddings capture both the article's own content AND the context of
its neighbours — making it easier to distinguish fake from real.

Architecture:
    Input (384) → GCNConv → ReLU → Dropout → GCNConv → ReLU → Linear → (64)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GCNConv
except ImportError:
    raise ImportError(
        "torch_geometric is not installed. Install it with:\n"
        "  pip install torch_geometric\n"
        "See https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html"
    )

RANDOM_SEED = 42


class GCN(nn.Module):
    """
    Two-layer Graph Convolutional Network.

    The network produces 64-dimensional node embeddings that serve as input
    to the downstream SVM classifier.
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 128,
        output_dim: int = 64,
        dropout: float = 0.3,
    ):
        """
        Args:
            input_dim:  Dimension of input node features (BERT embedding size).
            hidden_dim: Dimension of the hidden GCN layer.
            output_dim: Dimension of the output node embeddings.
            dropout:    Dropout probability applied between layers.
        """
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the GCN.

        Args:
            x:          Node feature matrix — shape (N, input_dim).
            edge_index: Graph connectivity in COO format — shape (2, E).

        Returns:
            Node embeddings — shape (N, output_dim).
        """
        # Layer 1: aggregate neighbour features, then ReLU + dropout
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Layer 2: second neighbourhood aggregation, then ReLU
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        return x  # 64-dim node embeddings


class GNNTrainer:
    """Wraps the GCN model with training and inference utilities."""

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 128,
        output_dim: int = 64,
        dropout: float = 0.3,
        lr: float = 0.01,
        device: str = "cpu",
    ):
        torch.manual_seed(RANDOM_SEED)
        self.device = torch.device(device)
        self.model = GCN(input_dim, hidden_dim, output_dim, dropout).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train(
        self,
        data,
        labeled_mask: torch.Tensor,
        num_epochs: int = 50,
    ) -> list[float]:
        """
        Train the GCN in a semi-supervised fashion.

        Loss is computed only on labeled nodes (labeled_mask=True). The GCN
        propagates information to unlabeled nodes through the graph edges.

        Args:
            data:         torch_geometric Data object (x, edge_index, y).
            labeled_mask: Boolean tensor of shape (N,) — True where label is known.
            num_epochs:   Number of training epochs.

        Returns:
            List of per-epoch training losses.
        """
        data = data.to(self.device)
        labeled_mask = labeled_mask.to(self.device)

        losses = []
        self.model.train()

        for epoch in range(1, num_epochs + 1):
            self.optimizer.zero_grad()

            # Forward pass — compute embeddings for ALL nodes
            embeddings = self.model(data.x, data.edge_index)

            # Classification head: a simple linear layer applied on the fly
            # We use the raw logits from a 2-class output appended here.
            # For training we need class logits, so we reuse conv output directly
            # with a small in-place projection (see note below).
            # --- We add a separate classification projection for the loss ---
            if not hasattr(self, "_clf_head"):
                self._clf_head = nn.Linear(embeddings.shape[1], 2).to(self.device)
                self._clf_optimizer = torch.optim.Adam(
                    list(self.model.parameters()) + list(self._clf_head.parameters()),
                    lr=self.optimizer.param_groups[0]["lr"],
                )
            self._clf_optimizer.zero_grad()

            logits = self._clf_head(embeddings)  # (N, 2)

            # Only compute loss on nodes that have a known label
            loss = F.cross_entropy(
                logits[labeled_mask], data.y[labeled_mask]
            )
            loss.backward()
            self._clf_optimizer.step()

            losses.append(loss.item())
            if epoch % 10 == 0 or epoch == 1:
                print(f"[GNN] Epoch {epoch:3d}/{num_epochs} | Loss: {loss.item():.4f}")

        return losses

    @torch.no_grad()
    def get_embeddings(self, data) -> torch.Tensor:
        """
        Extract 64-dim node embeddings from the trained GCN (no classification head).

        Args:
            data: torch_geometric Data object.

        Returns:
            Tensor of shape (N, 64).
        """
        self.model.eval()
        data = data.to(self.device)
        embeddings = self.model(data.x, data.edge_index)
        return embeddings.cpu()
