"""
train.py — Training and validation loop for the SnakeCNN.

Usage (from within snake_project/):
    python train.py

Or import and call train() from main.py.
"""

import os
import time
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from typing import Dict, Optional

import config
from model import SnakeCNN, SnakeLoss


# ── Metrics helpers ───────────────────────────────────────────────────────────

def binary_metrics(logits: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5) -> dict:
    """Compute accuracy, precision, recall, F1 from detection logits."""
    preds = (torch.sigmoid(logits.squeeze(-1)) >= threshold).long()
    lbls  = labels.long()
    TP = ((preds == 1) & (lbls == 1)).sum().float()
    FP = ((preds == 1) & (lbls == 0)).sum().float()
    FN = ((preds == 0) & (lbls == 1)).sum().float()
    TN = ((preds == 0) & (lbls == 0)).sum().float()
    acc  = (TP + TN) / (TP + TN + FP + FN + 1e-8)
    prec = TP / (TP + FP + 1e-8)
    rec  = TP / (TP + FN + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    return {
        "acc": acc.item(), "prec": prec.item(),
        "rec": rec.item(),  "f1": f1.item(),
    }


# ── One epoch ─────────────────────────────────────────────────────────────────

def run_epoch(
    model: SnakeCNN,
    loader,
    criterion: SnakeLoss,
    optimizer: Optional[optim.Optimizer],
    device: str,
    train: bool = True,
) -> dict:
    model.train() if train else model.eval()
    ctx = torch.enable_grad() if train else torch.no_grad()

    totals: Dict[str, float] = {
        "loss_total": 0, "loss_det": 0, "loss_reg": 0,
        "acc": 0, "prec": 0, "rec": 0, "f1": 0,
    }
    n_batches = 0

    with ctx:
        for x, labels, params in loader:
            x      = x.to(device)
            labels = labels.to(device)
            params = params.to(device)

            det_logit, reg_out = model(x)
            loss, info = criterion(det_logit, reg_out, labels, params)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            m = binary_metrics(det_logit.detach(), labels)
            for k, v in {**info, **m}.items():
                totals[k] += v
            n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


# ── Full training loop ────────────────────────────────────────────────────────

def train(
    train_loader,
    val_loader,
    n_epochs:     int   = config.N_EPOCHS,
    lr:           float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    device:       str   = config.DEVICE,
    checkpoint_dir: str = config.CHECKPOINT_DIR,
    pos_weight:   Optional[float] = config.SNAKE_POS_WEIGHT,
) -> SnakeCNN:
    """
    Full training routine.

    Returns the best model (highest val F1) with weights loaded.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    device = torch.device(device)

    model     = SnakeCNN().to(device)
    criterion = SnakeLoss(char_weight=config.CHAR_WEIGHT, pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = StepLR(optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'─'*60}")
    print(f"  SnakeCNN  |  {n_params:,} trainable params  |  device: {device}")
    print(f"{'─'*60}\n")

    history = {"train": [], "val": []}
    best_val_f1    = -1.0
    epochs_no_improve = 0
    best_ckpt      = os.path.join(checkpoint_dir, "best_model.pt")
    patience       = getattr(config, "EARLY_STOP_PATIENCE", 20)

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()

        tr = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va = run_epoch(model, val_loader,   criterion, None,      device, train=False)
        scheduler.step()

        history["train"].append(tr)
        history["val"].append(va)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{n_epochs} ({elapsed:.1f}s) | "
            f"train loss={tr['loss_total']:.4f} f1={tr['f1']:.3f} | "
            f"val   loss={va['loss_total']:.4f} f1={va['f1']:.3f} "
            f"prec={va['prec']:.3f} rec={va['rec']:.3f}"
        )

        # Save best checkpoint by val F1
        if va["f1"] > best_val_f1:
            best_val_f1 = va["f1"]
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_metrics": va,
                },
                best_ckpt,
            )
            print(f"  ✓ New best val F1={best_val_f1:.4f} — checkpoint saved.")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n  Early stopping: no val F1 improvement for {patience} epochs.")
                break

    # Load best weights
    checkpoint = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    print(f"\nTraining complete.  Best val F1 = {best_val_f1:.4f} "
          f"(epoch {checkpoint['epoch']})")

    # Save history
    import json
    hist_path = os.path.join(checkpoint_dir, "history.json")
    # convert to plain Python floats for JSON serialisation
    hist_json = {
        split: [{k: float(v) for k, v in ep.items()} for ep in epochs]
        for split, epochs in history.items()
    }
    with open(hist_path, "w") as fh:
        json.dump(hist_json, fh, indent=2)
    print(f"Training history saved to {hist_path}")

    return model
