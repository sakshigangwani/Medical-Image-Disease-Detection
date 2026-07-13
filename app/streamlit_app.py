"""Phase 5 — Streamlit demo: upload an X-ray, get prediction + confidence +
Grad-CAM overlay, side by side.

Run locally:
    streamlit run app/streamlit_app.py -- --checkpoint checkpoints/effnet_b0_finetune.pth

On Hugging Face Spaces, set the checkpoint path via the CHECKPOINT_PATH env var
(the model file is committed to the Space, e.g. ``model.pth``).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch

# Allow running from the repo without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pneumonia.config import load_config  # noqa: E402
from pneumonia.data.transforms import build_transforms  # noqa: E402
from pneumonia.gradcam import GradCAMExplainer  # noqa: E402
from pneumonia.models import build_model  # noqa: E402
from pneumonia.utils import get_device, load_checkpoint  # noqa: E402

DISCLAIMER = (
    "⚠️ **Research demo — not a medical device. Not for clinical use.** "
    "Trained on a single-source pediatric dataset; it classifies radiographs, it does not diagnose patients."
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT_PATH", "model.pth"))
    parser.add_argument("--config", default=os.environ.get("CONFIG_PATH", "configs/default.yaml"))
    # Streamlit passes its own args; ignore anything unknown.
    args, _ = parser.parse_known_args()
    return args


@st.cache_resource
def load_model(checkpoint: str, config: str):
    device = get_device()
    cfg = load_config(config)
    model = build_model(cfg)
    ckpt = load_checkpoint(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    threshold = ckpt.get("threshold") or cfg.threshold.value
    return model, cfg, device, float(threshold)


def preprocess(image_rgb: np.ndarray, cfg) -> torch.Tensor:
    transform = build_transforms(
        train=False,
        image_size=cfg.data.image_size,
        mean=list(cfg.transforms.mean),
        std=list(cfg.transforms.std),
    )
    return transform(image=image_rgb)["image"]


def main() -> None:
    args = _parse_args()
    st.set_page_config(page_title="Pneumonia X-ray Classifier", page_icon="🫁", layout="wide")
    st.title("🫁 Pneumonia Detection from Chest X-rays")
    st.caption("Transfer learning (EfficientNet-B0) + Grad-CAM interpretability")
    st.info(DISCLAIMER)

    if not Path(args.checkpoint).exists():
        st.error(
            f"Checkpoint '{args.checkpoint}' not found. Train a model first "
            f"(`make train-finetune`) or set CHECKPOINT_PATH."
        )
        st.stop()

    model, cfg, device, threshold = load_model(args.checkpoint, args.config)

    uploaded = st.file_uploader("Upload a chest X-ray (JPEG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.stop()

    import cv2

    file_bytes = np.frombuffer(uploaded.read(), np.uint8)
    gray = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        st.error("Could not read the uploaded image.")
        st.stop()
    image_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    tensor = preprocess(image_rgb, cfg)
    with torch.no_grad():
        prob = torch.softmax(model(tensor.unsqueeze(0).to(device)), dim=1)[0, 1].item()
    pred_label = "PNEUMONIA" if prob >= threshold else "NORMAL"
    confidence = prob if pred_label == "PNEUMONIA" else 1 - prob

    explainer = GradCAMExplainer(model, mean=list(cfg.transforms.mean), std=list(cfg.transforms.std))
    original, _heatmap, overlay = explainer.overlay(tensor, target_class=1, device=device)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input")
        st.image(original, use_container_width=True)
    with col2:
        st.subheader("Grad-CAM (pneumonia attention)")
        st.image(overlay, use_container_width=True)

    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    m1.metric("Prediction", pred_label)
    m2.metric("Confidence", f"{confidence:.1%}")
    m3.metric("P(pneumonia)", f"{prob:.3f}", help=f"Decision threshold = {threshold:.2f}")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(
        "The heatmap should concentrate on lung fields where consolidation/opacity appears. "
        "Heat on image corners or text markers indicates the model is keying on non-pathological cues."
    )


if __name__ == "__main__":
    main()
