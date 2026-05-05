"""
attack.py — Simple adversarial attack via synonym substitution.

Strategy: randomly replace 2–3 words in the input text with WordNet synonyms.
The perturbed text is then run through the full TruthLens pipeline to check
whether the model still classifies it correctly.

This tests the model's robustness to minor semantic-preserving edits —
a common real-world evasion technique used by misinformation authors.
"""

import random
import re
import numpy as np

import nltk

# Download required NLTK data (only runs once, then cached)
for pkg in ["wordnet", "averaged_perceptron_tagger", "punkt", "punkt_tab",
            "averaged_perceptron_tagger_eng"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

from nltk.corpus import wordnet

RANDOM_SEED = 42
NUM_REPLACEMENTS = 3  # how many words to swap per attack


def get_synonyms(word: str) -> list[str]:
    """
    Return a list of synonyms for a word from WordNet, excluding the word itself.

    Args:
        word: A single lowercase word.

    Returns:
        List of synonym strings (may be empty if no synsets found).
    """
    synonyms = set()
    for synset in wordnet.synsets(word):
        for lemma in synset.lemmas():
            candidate = lemma.name().replace("_", " ").lower()
            if candidate != word.lower():
                synonyms.add(candidate)
    return list(synonyms)


def synonym_attack(text: str, num_replacements: int = NUM_REPLACEMENTS, seed: int = RANDOM_SEED) -> str:
    """
    Replace up to `num_replacements` words with random WordNet synonyms.

    Only replaces alphabetic words (no punctuation, numbers, or stopwords).

    Args:
        text:             Input article/statement.
        num_replacements: Maximum number of word swaps.
        seed:             Random seed for reproducibility.

    Returns:
        Perturbed text string.
    """
    random.seed(seed)

    # Tokenise on whitespace boundaries, preserving punctuation
    tokens = re.findall(r"\w+|\W+", text)
    word_indices = [
        i for i, tok in enumerate(tokens)
        if re.match(r"^[a-zA-Z]{4,}$", tok)  # only alphabetic words ≥ 4 chars
    ]

    if not word_indices:
        return text  # nothing to replace

    # Shuffle candidate positions
    random.shuffle(word_indices)
    swaps_made = 0

    for idx in word_indices:
        if swaps_made >= num_replacements:
            break
        original_word = tokens[idx]
        synonyms = get_synonyms(original_word.lower())
        if synonyms:
            chosen = random.choice(synonyms)
            # Preserve original capitalisation
            if original_word[0].isupper():
                chosen = chosen.capitalize()
            tokens[idx] = chosen
            swaps_made += 1

    return "".join(tokens)


def run_attack(
    text: str,
    predict_fn,
    num_replacements: int = NUM_REPLACEMENTS,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Run an adversarial synonym attack and compare original vs perturbed predictions.

    Args:
        text:             Original article text.
        predict_fn:       Callable that takes a text string and returns
                          (label: int, proba: float) — e.g. from the Gradio pipeline.
        num_replacements: Number of synonym swaps.
        seed:             Random seed.

    Returns:
        Dict with keys:
            - original_text    : the input text
            - perturbed_text   : text after synonym substitution
            - original_label   : 0 (real) or 1 (fake)
            - perturbed_label  : 0 (real) or 1 (fake)
            - original_proba   : confidence in original prediction
            - perturbed_proba  : confidence in perturbed prediction
            - fooled           : True if label changed after attack
    """
    perturbed = synonym_attack(text, num_replacements=num_replacements, seed=seed)

    orig_label, orig_proba = predict_fn(text)
    pert_label, pert_proba = predict_fn(perturbed)

    fooled = orig_label != pert_label

    result = {
        "original_text": text,
        "perturbed_text": perturbed,
        "original_label": orig_label,
        "perturbed_label": pert_label,
        "original_proba": orig_proba,
        "perturbed_proba": pert_proba,
        "fooled": fooled,
    }

    label_name = {0: "REAL", 1: "FAKE"}
    print("\n[Attack] ─── Adversarial Attack Report ───")
    print(f"  Original  : [{label_name[orig_label]}  {orig_proba:.2%}] {text[:80]}...")
    print(f"  Perturbed : [{label_name[pert_label]}  {pert_proba:.2%}] {perturbed[:80]}...")
    print(f"  Model fooled? {'YES ⚠️' if fooled else 'NO  ✅'}")

    return result
