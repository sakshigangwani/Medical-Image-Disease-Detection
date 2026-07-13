---
title: Pneumonia X-ray Classifier
emoji: 🫁
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.30.0
app_file: streamlit_app.py
pinned: false
license: mit
---

# Pneumonia Detection from Chest X-rays

Upload a chest X-ray and get a pneumonia/normal prediction, a confidence score,
and a Grad-CAM overlay showing where the model looked.

> ⚠️ **Research demo — not a medical device. Not for clinical use.** The model
> is trained on a single-source pediatric dataset and classifies radiographs;
> it does not diagnose patients.

## Deploying to Hugging Face Spaces

This directory is self-contained for a Streamlit Space. To deploy:

1. Create a new **Streamlit** Space on Hugging Face.
2. Copy `streamlit_app.py`, `requirements.txt` and this `README.md` into it.
3. Add the trained checkpoint as `model.pth` and a copy of `configs/default.yaml`
   (or set `CHECKPOINT_PATH` / `CONFIG_PATH` env vars in the Space settings).
4. Also include the `pneumonia` package — either `pip install` it via
   `requirements.txt` (add `pneumonia-detection @ git+<your-repo>`), or copy the
   `src/pneumonia` directory alongside the app.

The app reads `CHECKPOINT_PATH` (default `model.pth`) and `CONFIG_PATH`
(default `configs/default.yaml`).
