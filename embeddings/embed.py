"""
embed.py — Generate BERT embeddings for news article texts.

Uses the lightweight all-MiniLM-L6-v2 sentence-transformer model to encode
texts into 384-dimensional dense vectors. Embeddings are cached to disk so
they are only computed once.
"""

import os
import numpy as np
from sentence_transformers import SentenceTransformer

# Path where cached embeddings will be stored
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
EMBED_CACHE_FILE = os.path.join(CACHE_DIR, "embeddings_cache.npy")

# The lightweight model — 384-dim output, fast on CPU
MODEL_NAME = "all-MiniLM-L6-v2"


def get_embeddings(texts: list[str], force_recompute: bool = False) -> np.ndarray:
    """
    Encode a list of texts into 384-dim sentence embeddings.

    If a cached .npy file exists and force_recompute=False, load from cache.
    Otherwise compute embeddings using sentence-transformers and save to cache.

    Args:
        texts: List of article/statement strings.
        force_recompute: If True, ignore cache and recompute.

    Returns:
        NumPy array of shape (N, 384).
    """
    if not force_recompute and os.path.exists(EMBED_CACHE_FILE):
        print(f"[embed] Loading cached embeddings from {EMBED_CACHE_FILE}")
        embeddings = np.load(EMBED_CACHE_FILE)
        if embeddings.shape[0] == len(texts):
            print(f"[embed] Cache hit — shape {embeddings.shape}")
            return embeddings
        else:
            print(f"[embed] Cache size mismatch ({embeddings.shape[0]} vs {len(texts)}). Recomputing...")

    print(f"[embed] Loading sentence-transformer model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"[embed] Encoding {len(texts)} texts (this may take a few minutes)...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalise so cosine sim = dot product
    )

    os.makedirs(CACHE_DIR, exist_ok=True)
    np.save(EMBED_CACHE_FILE, embeddings)
    print(f"[embed] Saved embeddings to {EMBED_CACHE_FILE} — shape {embeddings.shape}")
    return embeddings


def embed_single(text: str) -> np.ndarray:
    """
    Encode a single text string into a 384-dim embedding vector.

    Used at inference time by the Gradio app.

    Args:
        text: The article/statement text.

    Returns:
        NumPy array of shape (384,).
    """
    model = SentenceTransformer(MODEL_NAME)
    embedding = model.encode(
        [text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embedding[0]
