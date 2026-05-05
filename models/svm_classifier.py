"""
svm_classifier.py — SVM classifier on top of GNN node embeddings.

The SVM receives 64-dim embeddings produced by the GCN and learns to separate
real from fake news. We use an RBF kernel with probability=True so we can
output confidence scores in the Gradio app.
"""

import os
import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Where trained SVM and scaler are saved
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
SVM_PATH = os.path.join(MODEL_DIR, "svm_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

RANDOM_SEED = 42


class SVMClassifier:
    """
    RBF-kernel Support Vector Machine that operates on GNN embeddings.

    A StandardScaler is fit jointly so inference doesn't require the caller
    to remember to scale inputs.
    """

    def __init__(self, C: float = 1.0, gamma: str = "scale"):
        """
        Args:
            C:     Regularisation parameter (higher → less regularisation).
            gamma: Kernel coefficient — 'scale' uses 1/(n_features * X.var()).
        """
        self.scaler = StandardScaler()
        self.svm = SVC(
            kernel="rbf",
            C=C,
            gamma=gamma,
            probability=True,  # needed for predict_proba()
            random_state=RANDOM_SEED,
        )
        self.is_trained = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVMClassifier":
        """
        Scale features and fit the SVM.

        Args:
            X: Embedding matrix — shape (N, 64).
            y: Binary labels — shape (N,).

        Returns:
            self (for chaining).
        """
        print(f"[SVM] Fitting on {X.shape[0]} samples with {X.shape[1]}-dim features...")
        X_scaled = self.scaler.fit_transform(X)
        self.svm.fit(X_scaled, y)
        self.is_trained = True
        print("[SVM] Training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict binary labels for new embeddings.

        Args:
            X: Embedding matrix — shape (N, 64).

        Returns:
            Integer array of predictions — shape (N,).
        """
        X_scaled = self.scaler.transform(X)
        return self.svm.predict(X_scaled)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Return class probabilities for each sample.

        Args:
            X: Embedding matrix — shape (N, 64).

        Returns:
            Float array of shape (N, 2) — columns are [P(real), P(fake)].
        """
        X_scaled = self.scaler.transform(X)
        return self.svm.predict_proba(X_scaled)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Compute accuracy, F1, and a full classification report.

        Args:
            X: Embedding matrix.
            y: True binary labels.

        Returns:
            Dict with keys 'accuracy', 'f1', 'report'.
        """
        preds = self.predict(X)
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, average="binary")
        report = classification_report(y, preds, target_names=["real", "fake"])
        print(f"[SVM] Accuracy: {acc:.4f} | F1: {f1:.4f}")
        print(report)
        return {"accuracy": acc, "f1": f1, "report": report, "predictions": preds}

    def save(self):
        """Persist the trained SVM and scaler to disk."""
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(SVM_PATH, "wb") as f:
            pickle.dump(self.svm, f)
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(self.scaler, f)
        print(f"[SVM] Model saved to {SVM_PATH}")

    def load(self):
        """Load a previously saved SVM and scaler from disk."""
        with open(SVM_PATH, "rb") as f:
            self.svm = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)
        self.is_trained = True
        print(f"[SVM] Model loaded from {SVM_PATH}")
        return self
