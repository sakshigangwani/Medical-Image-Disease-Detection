"""Training / evaluation engine.

``predict`` returns per-sample P(pneumonia) so all metric and threshold logic
operates on probabilities. ``fit`` runs the loop with AMP, cosine scheduling,
early stopping, best-checkpoint selection and optional W&B logging.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import ClassificationMetrics, compute_metrics
from .utils import get_logger, save_checkpoint

logger = get_logger()


@dataclass
class TrainState:
    best_metric: float
    best_epoch: int = 0
    best_metrics: Optional[ClassificationMetrics] = None
    history: list[dict] = field(default_factory=list)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, y_prob) where y_prob = P(pneumonia) = softmax[:, 1]."""
    model.eval()
    all_probs, all_labels = [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_probs.append(probs.cpu().numpy())
        all_labels.append(batch["label"].numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> ClassificationMetrics:
    y_true, y_prob = predict(model, loader, device)
    return compute_metrics(y_true, y_prob, threshold=threshold)


def _build_optimizer(model: nn.Module, cfg: DictConfig) -> torch.optim.Optimizer:
    o = cfg.optim
    if hasattr(model, "param_groups"):
        groups = model.param_groups(head_lr=o.lr, backbone_lr=o.backbone_lr)
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": o.lr}]
    return torch.optim.AdamW(groups, lr=o.lr, weight_decay=o.weight_decay)


def _build_scheduler(optimizer, cfg: DictConfig, steps_per_epoch: int):
    o = cfg.optim
    if o.scheduler != "cosine":
        return None
    warmup_steps = o.warmup_epochs * steps_per_epoch
    total_steps = o.epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, cfg, epoch) -> float:
    model.train()
    running = 0.0
    use_amp = cfg.optim.amp and device.type == "cuda"
    pbar = tqdm(loader, desc=f"epoch {epoch} [train]", leave=False)
    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            if cfg.optim.grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.optim.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        running += loss.item() * images.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    return running / len(loader.dataset)


def _monitor_value(metrics: ClassificationMetrics, monitor: str) -> float:
    key = monitor.replace("val_", "")
    return getattr(metrics, key)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    cfg: DictConfig,
    device: torch.device,
    checkpoint_path: str | Path,
    wandb_run=None,
) -> TrainState:
    """Full training loop. Selects and saves the best checkpoint by ``cfg.optim.monitor``."""
    model.to(device)
    criterion.to(device)
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.optim.amp and device.type == "cuda")

    mode = cfg.optim.monitor_mode
    state = TrainState(best_metric=-math.inf if mode == "max" else math.inf)
    patience = cfg.optim.early_stopping_patience
    epochs_no_improve = 0

    for epoch in range(1, cfg.optim.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device, cfg, epoch
        )
        val_metrics = evaluate(model, val_loader, device, threshold=cfg.threshold.value)
        current = _monitor_value(val_metrics, cfg.optim.monitor)

        record = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.as_dict().items()}}
        state.history.append(record)
        logger.info("epoch %-2d | train_loss=%.4f | val %s", epoch, train_loss, val_metrics.summary())
        if wandb_run is not None:
            wandb_run.log(record)

        improved = (current > state.best_metric) if mode == "max" else (current < state.best_metric)
        if improved:
            state.best_metric = current
            state.best_epoch = epoch
            state.best_metrics = val_metrics
            epochs_no_improve = 0
            from .config import to_container
            save_checkpoint(
                checkpoint_path,
                model,
                config=to_container(cfg),
                metrics=val_metrics.as_dict(),
                threshold=cfg.threshold.value,
                epoch=epoch,
            )
            logger.info("  ↳ new best (%s=%.4f) — checkpoint saved", cfg.optim.monitor, current)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping at epoch %d (no improvement in %d epochs).", epoch, patience)
                break

    logger.info("Best %s=%.4f at epoch %d.", cfg.optim.monitor, state.best_metric, state.best_epoch)
    return state
