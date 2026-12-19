"""Train DermaScan: freeze, then fine-tune, tune the threshold on validation.

Run it with::

    python -m src.train --epochs-frozen 2 --epochs-finetune 3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import class_counts, describe, prepare
from src.model import build_model, save_checkpoint, set_backbone_trainable, trainable_parameters


def set_seed(seed: int) -> None:
    """Make a run repeatable."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based ROC-AUC, so the project needs no extra dependency for it."""
    positives = labels == 1
    n_pos = int(positives.sum())
    n_neg = int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Accuracy, precision, recall, F1 and AUC at one threshold."""
    predictions = (scores >= threshold).astype(int)
    tp = int(((predictions == 1) & (labels == 1)).sum())
    fp = int(((predictions == 1) & (labels == 0)).sum())
    fn = int(((predictions == 0) & (labels == 1)).sum())
    tn = int(((predictions == 0) & (labels == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": roc_auc(labels, scores),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


@torch.no_grad()
def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device,
              optimiser: torch.optim.Optimizer | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """One pass over a loader; trains when an optimiser is given."""
    training = optimiser is not None
    model.train(training)
    total_loss, seen = 0.0, 0
    all_scores, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)
        targets = labels.float().unsqueeze(1).to(device)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()

        total_loss += float(loss) * len(labels)
        seen += len(labels)
        all_scores.append(torch.sigmoid(logits).detach().cpu().numpy().ravel())
        all_labels.append(labels.numpy().ravel())

    return total_loss / max(seen, 1), np.concatenate(all_labels), np.concatenate(all_scores)


def tune_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, float]]:
    """Pick the threshold that maximises F1 on the validation split only."""
    best_threshold, best_metrics = 0.5, binary_metrics(labels, scores, 0.5)
    for threshold in np.arange(0.05, 0.96, 0.01):
        metrics = binary_metrics(labels, scores, float(threshold))
        if metrics["f1"] > best_metrics["f1"]:
            best_threshold, best_metrics = float(threshold), metrics
    return best_threshold, best_metrics


def train(args: argparse.Namespace) -> dict[str, Any]:
    """The whole run: two stages, validation every epoch, best checkpoint saved."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits, loaders = prepare(seed=args.seed, batch_size=args.batch_size, workers=args.workers)
    print(describe(splits))

    negatives, positives = class_counts(splits.train)
    pos_weight = torch.tensor([negatives / max(positives, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = build_model(pretrained=True).to(device)
    history: list[dict[str, Any]] = []
    best_auc, best_state = -1.0, None

    stages = [
        ("frozen", args.epochs_frozen, args.lr_head, False),
        ("finetune", args.epochs_finetune, args.lr_backbone, True),
    ]

    for stage_name, epochs, lr, unfreeze in stages:
        if epochs <= 0:
            continue
        set_backbone_trainable(model, unfreeze)
        optimiser = torch.optim.AdamW(trainable_parameters(model), lr=lr, weight_decay=1e-4)

        for epoch in range(1, epochs + 1):
            started = time.time()
            train_loss, _, _ = run_epoch(model, loaders["train"], criterion, device, optimiser)
            val_loss, val_labels, val_scores = run_epoch(model, loaders["val"], criterion, device)
            metrics = binary_metrics(val_labels, val_scores, 0.5)

            print(f"[{stage_name}] epoch {epoch}/{epochs} "
                  f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"val_auc={metrics['auc']:.4f} val_f1={metrics['f1']:.4f} "
                  f"({time.time() - started:.1f}s)")

            history.append({"stage": stage_name, "epoch": epoch, "train_loss": train_loss,
                            "val_loss": val_loss, **metrics})

            if metrics["auc"] > best_auc:
                best_auc = metrics["auc"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")

    model.load_state_dict(best_state)
    _, val_labels, val_scores = run_epoch(model, loaders["val"], criterion, device)
    threshold, val_metrics = tune_threshold(val_labels, val_scores)

    meta = {
        "dataset": "HAM10000 (marmal88/skin_cancer)",
        "backbone": "resnet18",
        "image_size": 224,
        "seed": args.seed,
        "best_val_auc": best_auc,
        "val_metrics_at_tuned_threshold": val_metrics,
        "epochs_frozen": args.epochs_frozen,
        "epochs_finetune": args.epochs_finetune,
        "train_images": int(len(splits.train)),
        "val_images": int(len(splits.val)),
        "test_images": int(len(splits.test)),
        "train_lesions": int(splits.train["group"].nunique()),
        "history": history,
    }
    save_checkpoint(args.out, model, threshold, meta)
    Path(args.out).with_suffix(".json").write_text(json.dumps(meta, indent=2))

    print(f"tuned threshold {threshold:.2f} on validation, "
          f"val F1 {val_metrics['f1']:.4f}, val AUC {val_metrics['auc']:.4f}")
    print(f"saved {args.out}")
    return meta


def parse_args() -> argparse.Namespace:
    """Command line options."""
    parser = argparse.ArgumentParser(description="Train the DermaScan classifier.")
    parser.add_argument("--epochs-frozen", type=int, default=2, help="epochs with the backbone frozen")
    parser.add_argument("--epochs-finetune", type=int, default=3, help="epochs with the whole network")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3, help="learning rate for the head")
    parser.add_argument("--lr-backbone", type=float, default=1e-4, help="learning rate for fine-tuning")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="checkpoints/dermascan.pt")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
