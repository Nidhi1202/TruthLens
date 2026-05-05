"""
loader.py — Load and preprocess the LIAR dataset.

Tries two strategies in order:
  1. HuggingFace `datasets` library (works with datasets < 3.0 or with parquet mirror)
  2. Direct TSV download from GitHub (robust fallback for datasets 3.x which dropped
     support for script-based datasets like the original liar.py)

Output: DataFrame with columns  text (str)  and  label (int: 0=real, 1=fake).
"""

import io
import os
import urllib.request
import pandas as pd

# ── Label mapping ─────────────────────────────────────────────────────────────
REAL_LABELS = {"true", "mostly-true", "half-true"}
FAKE_LABELS = {"false", "barely-true", "pants-fire"}

# Column index of each field in the LIAR TSV files
_COL_LABEL = 1
_COL_STATEMENT = 2

# Raw TSV files hosted on a public GitHub mirror of the original LIAR dataset
_TSV_URLS = {
    "train":      "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/train.tsv",
    "validation": "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/valid.tsv",
    "test":       "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/test.tsv",
}

# Local cache directory (same folder as this file)
_CACHE_DIR = os.path.join(os.path.dirname(__file__))


def binarize_label(label: str) -> int:
    """Convert a 6-class LIAR label string into binary 0 (real) or 1 (fake).

    Raises ValueError for labels outside our binary scheme (e.g. 'not-known').
    """
    if label in REAL_LABELS:
        return 0
    elif label in FAKE_LABELS:
        return 1
    else:
        raise ValueError(f"Unknown label: '{label}'")


# ── Strategy 1 — HuggingFace datasets library ─────────────────────────────────

def _load_via_hf(split: str) -> pd.DataFrame:
    """Attempt to load LIAR via the HuggingFace datasets library."""
    from datasets import load_dataset

    # Try the standard identifier; trust_remote_code needed for older builds
    dataset = load_dataset("liar", split=split, trust_remote_code=True)

    records = []
    label_names = dataset.features["label"].names
    for item in dataset:
        label_str = label_names[item["label"]]
        try:
            binary = binarize_label(label_str)
        except ValueError:
            continue
        text = item["statement"].strip()
        if text:
            records.append({"text": text, "label": binary})

    return pd.DataFrame(records)


# ── Strategy 2 — direct TSV download ─────────────────────────────────────────

def _tsv_cache_path(split: str) -> str:
    name_map = {"validation": "valid"}
    fname = f"{name_map.get(split, split)}.tsv"
    return os.path.join(_CACHE_DIR, fname)


def _load_via_tsv(split: str) -> pd.DataFrame:
    """Download (or load from cache) the raw LIAR TSV and parse it."""
    url = _TSV_URLS[split]
    cache_path = _tsv_cache_path(split)

    if os.path.exists(cache_path):
        print(f"[loader]   Using cached TSV: {cache_path}")
        raw = open(cache_path, encoding="utf-8").read()
    else:
        print(f"[loader]   Downloading TSV from {url}")
        with urllib.request.urlopen(url, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write(raw)

    records = []
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) <= max(_COL_LABEL, _COL_STATEMENT):
            continue
        label_str = parts[_COL_LABEL].strip()
        statement = parts[_COL_STATEMENT].strip()
        try:
            binary = binarize_label(label_str)
        except ValueError:
            continue
        if statement:
            records.append({"text": statement, "label": binary})

    return pd.DataFrame(records)


# ── Public interface ──────────────────────────────────────────────────────────

def load_liar_dataset(split: str = "train") -> pd.DataFrame:
    """
    Load the LIAR dataset for one split, trying HuggingFace first then TSV fallback.

    Args:
        split: 'train', 'validation', or 'test'.

    Returns:
        DataFrame with columns  text  and  label  (0=real, 1=fake).
    """
    print(f"[loader] Loading LIAR dataset (split='{split}')...")

    # Strategy 1: HuggingFace datasets
    try:
        df = _load_via_hf(split)
        if len(df) > 0:
            print(f"[loader] Loaded {len(df)} samples via HuggingFace "
                  f"| real={(df['label']==0).sum()} fake={(df['label']==1).sum()}")
            return df
        raise ValueError("Empty dataset returned by HuggingFace loader")
    except Exception as hf_err:
        print(f"[loader] HuggingFace loader failed ({hf_err}). Falling back to TSV download...")

    # Strategy 2: raw TSV files
    df = _load_via_tsv(split)
    print(f"[loader] Loaded {len(df)} samples via TSV "
          f"| real={(df['label']==0).sum()} fake={(df['label']==1).sum()}")
    return df


def load_all_splits() -> pd.DataFrame:
    """Load train + validation + test splits and return a single DataFrame."""
    dfs = []
    for split in ["train", "validation", "test"]:
        try:
            dfs.append(load_liar_dataset(split))
        except Exception as e:
            print(f"[loader] Warning: could not load split '{split}': {e}")

    if not dfs:
        raise RuntimeError(
            "[loader] All splits failed to load. "
            "Check your internet connection and that the URLs in _TSV_URLS are reachable."
        )

    combined = pd.concat(dfs, ignore_index=True)
    print(f"[loader] Combined dataset: {len(combined)} total samples")
    return combined
