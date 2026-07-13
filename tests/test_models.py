import torch
from omegaconf import OmegaConf

from pneumonia.models import build_model, gradcam_target_layers


def _cfg(**model_overrides):
    base = {
        "model": {
            "arch": "cnn_scratch",
            "pretrained": False,
            "num_classes": 2,
            "freeze_backbone": False,
            "unfreeze_last_n_blocks": -1,
            "dropout": 0.3,
        }
    }
    base["model"].update(model_overrides)
    return OmegaConf.create(base)


def test_small_cnn_forward_shape():
    model = build_model(_cfg())
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 2)


def test_small_cnn_exposes_gradcam_layers():
    model = build_model(_cfg())
    layers = gradcam_target_layers(model)
    assert isinstance(layers, list) and len(layers) == 1


def test_frozen_backbone_only_trains_head():
    """The frozen config should leave the backbone conv layers untrainable."""
    model = build_model(_cfg(arch="resnet18", pretrained=False, freeze_backbone=True))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    # Only classifier params train; every trainable param should be in the head.
    assert trainable, "expected the classifier head to be trainable"
    assert all("fc" in n or "classifier" in n for n in trainable)


def test_discriminative_param_groups():
    model = build_model(_cfg(arch="resnet18", pretrained=False))
    groups = model.param_groups(head_lr=1e-3, backbone_lr=1e-5)
    lrs = {g["lr"] for g in groups}
    assert 1e-3 in lrs and 1e-5 in lrs
