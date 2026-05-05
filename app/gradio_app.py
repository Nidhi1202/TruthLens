"""
gradio_app.py — TruthLens Gradio web interface.

Lets users paste a news article and get:
    - A REAL ✅ / FAKE 🚨 verdict with confidence score
    - The PCA cluster plot (pre-generated during training)
    - An optional adversarial attack result showing if rephrasing fools the model

All inference runs locally — no external API calls needed after training.
"""

import os
import sys
import pickle
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA_DIR = os.path.join(ROOT, "data")
GNN_SAVE_PATH = os.path.join(DATA_DIR, "gnn_model.pt")
PCA_PLOT_PATH = os.path.join(DATA_DIR, "pca_plot.png")

# ── lazy-loaded globals so the model is only loaded once ─────────────────────
_gnn_trainer = None
_svm = None
_graph_data = None


def _load_models():
    """Load GNN + SVM from disk (called once on first inference)."""
    global _gnn_trainer, _svm

    if _gnn_trainer is not None and _svm is not None:
        return  # already loaded

    # -- SVM --
    from models.svm_classifier import SVMClassifier
    _svm = SVMClassifier()
    _svm.load()

    # -- GNN --
    from models.gnn import GNNTrainer, GCN
    _gnn_trainer = GNNTrainer(input_dim=384, hidden_dim=128, output_dim=64)
    state = torch.load(GNN_SAVE_PATH, map_location="cpu", weights_only=True)
    _gnn_trainer.model.load_state_dict(state)
    _gnn_trainer.model.eval()

    print("[app] Models loaded successfully.")


def _embed_and_classify(text: str) -> tuple[int, float]:
    """
    Full inference pipeline for a single article text.

    Strategy:
        1. Embed the text with sentence-transformers (384-dim).
        2. Create a tiny graph with just this one node and no edges.
           The GCN still processes it — it simply won't aggregate neighbours,
           so the output reflects the raw content embedding.
        3. Pass the 64-dim GCN output to the SVM for classification.

    Returns:
        (label, confidence) where label is 0=real or 1=fake and
        confidence is the probability of the predicted class.
    """
    _load_models()

    from embeddings.embed import embed_single

    try:
        from torch_geometric.data import Data
    except ImportError:
        raise ImportError("torch_geometric is required. See requirements.txt.")

    # 1. Embed
    emb = embed_single(text)                             # (384,)
    x = torch.tensor(emb, dtype=torch.float32).unsqueeze(0)  # (1, 384)

    # 2. Single-node graph (no edges → GCN acts as a pure MLP on this node)
    edge_index = torch.zeros((2, 0), dtype=torch.long)
    data = Data(x=x, edge_index=edge_index)

    # 3. GCN forward pass
    with torch.no_grad():
        node_emb = _gnn_trainer.model(data.x, data.edge_index)  # (1, 64)

    node_emb_np = node_emb.numpy()                       # (1, 64)

    # 4. SVM classification
    label = int(_svm.predict(node_emb_np)[0])
    proba = float(_svm.predict_proba(node_emb_np)[0][label])

    return label, proba


def predict(article_text: str) -> tuple[str, str]:
    """
    Gradio prediction callback.

    Args:
        article_text: Raw text pasted by the user.

    Returns:
        (verdict string, confidence string) shown in the Gradio UI.
    """
    if not article_text or not article_text.strip():
        return "⚠️ Please enter an article or statement.", ""

    try:
        label, confidence = _embed_and_classify(article_text.strip())
    except Exception as e:
        return f"❌ Error during inference: {e}", ""

    if label == 1:
        verdict = "🚨 FAKE NEWS"
        color_label = "**FAKE 🚨**"
    else:
        verdict = "✅ REAL NEWS"
        color_label = "**REAL ✅**"

    confidence_str = f"Confidence: {confidence:.1%}"
    return verdict, confidence_str


def adversarial_test(article_text: str) -> str:
    """
    Run a synonym-swap adversarial attack and report if the model was fooled.

    Args:
        article_text: Original article text.

    Returns:
        A formatted string describing the attack result.
    """
    if not article_text or not article_text.strip():
        return "⚠️ Enter an article first."

    try:
        from adversarial.attack import run_attack

        result = run_attack(
            text=article_text.strip(),
            predict_fn=_embed_and_classify,
        )
    except Exception as e:
        return f"❌ Attack error: {e}"

    label_name = {0: "REAL ✅", 1: "FAKE 🚨"}
    lines = [
        f"**Original prediction:** {label_name[result['original_label']]}  ({result['original_proba']:.1%})",
        f"**Perturbed prediction:** {label_name[result['perturbed_label']]}  ({result['perturbed_proba']:.1%})",
        "",
        f"**Perturbed text:** {result['perturbed_text']}",
        "",
        f"**Model fooled?** {'YES ⚠️  — adversarial attack succeeded!' if result['fooled'] else 'NO ✅  — model is robust to this perturbation.'}",
    ]
    return "\n".join(lines)


# ── Build Gradio UI ───────────────────────────────────────────────────────────

def build_app():
    import gradio as gr

    with gr.Blocks(title="TruthLens — Fake News Detector", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            """
            # TruthLens — Fake News Detector
            Paste a news article or statement below.
            The system uses **BERT embeddings → GNN → SVM** to classify it as real or fake.
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                article_input = gr.Textbox(
                    label="News Article / Statement",
                    placeholder="Paste your article or statement here...",
                    lines=8,
                )
                with gr.Row():
                    classify_btn = gr.Button("Classify", variant="primary")
                    attack_btn = gr.Button("Run Adversarial Attack", variant="secondary")

                verdict_out = gr.Textbox(label="Verdict", interactive=False)
                confidence_out = gr.Textbox(label="Confidence", interactive=False)
                attack_out = gr.Markdown(label="Adversarial Attack Result")

            with gr.Column(scale=1):
                pca_image = gr.Image(
                    label="PCA Cluster Plot (Real vs Fake)",
                    value=PCA_PLOT_PATH if os.path.exists(PCA_PLOT_PATH) else None,
                    interactive=False,
                )

        classify_btn.click(
            fn=predict,
            inputs=[article_input],
            outputs=[verdict_out, confidence_out],
        )

        attack_btn.click(
            fn=adversarial_test,
            inputs=[article_input],
            outputs=[attack_out],
        )

        gr.Examples(
            examples=[
                ["Scientists discover that drinking bleach cures cancer, government hiding the cure."],
                ["The Federal Reserve raised interest rates by 0.25 percentage points at its latest meeting."],
                ["Obama was born in Kenya and is not a real American citizen."],
                ["Congress passed a bipartisan infrastructure bill allocating funds for bridge repairs."],
            ],
            inputs=[article_input],
        )

    return app


if __name__ == "__main__":
    # Pre-load models before accepting requests
    _load_models()
    app = build_app()
    app.launch(share=False, server_name="0.0.0.0", server_port=7860)
