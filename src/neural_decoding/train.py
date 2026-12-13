"""Training loop for the neural-network decoders.

Early stopping is on validation R-squared rather than loss, because R-squared is
the number that gets reported and the two can diverge once the decoder
starts fitting the scale of the output well but its shape badly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .metrics import DecodeScores, evaluate

__all__ = ["TrainConfig", "History", "train_model", "predict"]


@dataclass
class TrainConfig:
    """Optimisation settings."""

    epochs: int = 60
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 12
    """Epochs without validation improvement before stopping early."""

    warmup_epochs: int = 3
    num_workers: int = 0
    device: str = "auto"
    seed: int = 0
    checkpoint: Path | None = None


@dataclass
class History:
    """Per-epoch record of a training run."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_r2: list[float] = field(default_factory=list)
    best_epoch: int = -1
    best_val_r2: float = -np.inf

    def as_dict(self) -> dict:
        return {
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_r2": self.val_r2,
            "best_epoch": self.best_epoch,
            "best_val_r2": self.best_val_r2,
        }


def _loaders(X_train, y_train, X_val, y_val, cfg: TrainConfig):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    def make(X, y, shuffle):
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            num_workers=cfg.num_workers,
            drop_last=False,
        )

    return make(X_train, y_train, True), make(X_val, y_val, False)


def train_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: TrainConfig | None = None,
    *,
    verbose: bool = True,
) -> tuple[object, History]:
    """Fit a decoder, returning it with the best validation weights restored."""
    import torch
    from torch import nn

    from .device import describe, pick_device, seed_everything

    cfg = cfg or TrainConfig()
    seed_everything(cfg.seed)

    device = pick_device(cfg.device)
    if verbose:
        print(f"training on {describe(device)}")

    model = model.to(device)
    train_loader, val_loader = _loaders(X_train, y_train, X_val, y_val, cfg)

    # Huber rather than MSE: spike data produces occasional wild bins, and
    # squared error lets those dominate the gradient.
    criterion = nn.HuberLoss(delta=1.0)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    steps_per_epoch = max(len(train_loader), 1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=cfg.lr,
        total_steps=cfg.epochs * steps_per_epoch,
        pct_start=cfg.warmup_epochs / max(cfg.epochs, 1),
    )

    history = History()
    best_state: dict | None = None
    epochs_without_gain = 0

    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimiser.step()
            scheduler.step()

            running += loss.item() * len(xb)
            n_seen += len(xb)

        train_loss = running / max(n_seen, 1)

        # --- validation ---
        model.eval()
        preds, trues, val_running, val_seen = [], [], 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                out = model(xb)
                val_running += criterion(out, yb).item() * len(xb)
                val_seen += len(xb)
                preds.append(out.cpu().numpy())
                trues.append(yb.cpu().numpy())

        val_loss = val_running / max(val_seen, 1)
        val_r2 = evaluate(np.concatenate(trues), np.concatenate(preds)).r2_mean

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_r2.append(val_r2)

        if val_r2 > history.best_val_r2:
            history.best_val_r2 = val_r2
            history.best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_gain = 0
            marker = " *"
        else:
            epochs_without_gain += 1
            marker = ""

        if verbose:
            print(
                f"  epoch {epoch + 1:3d}/{cfg.epochs}  "
                f"train {train_loss:.4f}  val {val_loss:.4f}  "
                f"val R2 {val_r2:.4f}{marker}"
            )

        if epochs_without_gain >= cfg.patience:
            if verbose:
                print(f"  early stop: no gain in {cfg.patience} epochs")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            print(
                f"  restored epoch {history.best_epoch + 1} "
                f"(val R2 {history.best_val_r2:.4f})"
            )

    if cfg.checkpoint is not None:
        cfg.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "history": history.as_dict()}, cfg.checkpoint)

    return model, history


def predict(model, X: np.ndarray, *, device: str = "auto", batch_size: int = 512) -> np.ndarray:
    """Run a trained decoder over ``X`` in batches."""
    import torch

    from .device import pick_device

    dev = pick_device(device)
    model = model.to(dev).eval()

    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).to(dev)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out)


def score(model, X: np.ndarray, y: np.ndarray, **kwargs) -> DecodeScores:
    """Convenience: predict then evaluate."""
    return evaluate(y, predict(model, X, **kwargs))
