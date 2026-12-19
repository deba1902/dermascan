"""Score one image, explain the score in a sentence, and draw a Grad-CAM.

From the terminal::

    python -m src.predict path/to/lesion.jpg --checkpoint checkpoints/dermascan.pt
"""

from __future__ import annotations

import argparse
import base64
import io
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.data import IMAGE_SIZE, build_transform
from src.model import load_checkpoint

DEFAULT_CHECKPOINT = "checkpoints/dermascan.pt"


class GradCAM:
    """Grad-CAM on one convolutional layer."""

    def __init__(self, model: nn.Module, layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._forward_handle = layer.register_forward_hook(self._save_activations)
        self._backward_handle = layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
        self.activations = output

    def _save_gradients(self, module: nn.Module, grad_input: Any, grad_output: Any) -> None:
        self.gradients = grad_output[0]

    def close(self) -> None:
        """Remove the hooks so a cached model does not collect them."""
        self._forward_handle.remove()
        self._backward_handle.remove()

    def __call__(self, batch: torch.Tensor) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(batch)
        logits.sum().backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.squeeze().detach().cpu().numpy()


def _colourise(cam: np.ndarray) -> np.ndarray:
    """A small blue-to-red map, so the app needs no plotting library."""
    r = np.clip(1.5 - np.abs(cam * 4 - 3), 0, 1)
    g = np.clip(1.5 - np.abs(cam * 4 - 2), 0, 1)
    b = np.clip(1.5 - np.abs(cam * 4 - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def _overlay(image: Image.Image, cam: np.ndarray) -> Image.Image:
    """Blend the heat map over the photo."""
    base = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    heat = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((IMAGE_SIZE, IMAGE_SIZE))) / 255.0
    colour = _colourise(heat)
    mixed = np.clip(0.55 * np.array(base) / 255.0 + 0.45 * colour, 0, 1)
    return Image.fromarray((mixed * 255).astype(np.uint8))


def _quadrant(cam: np.ndarray) -> str:
    """Where the heat sits, in words."""
    size = cam.shape[0]
    half = size // 2
    top = cam[:half].sum()
    bottom = cam[half:].sum()
    left = cam[:, :half].sum()
    right = cam[:, half:].sum()
    vertical = "upper" if top >= bottom else "lower"
    horizontal = "left" if left >= right else "right"
    return f"{vertical}-{horizontal}"


def _explain(answer: str, score: float, cam: np.ndarray) -> str:
    """One sentence tying the score to where the model looked."""
    where = _quadrant(cam)
    if answer == "malignant":
        return (f"The model scored this lesion {score:.2f} for malignancy, with most of its "
                f"attention on the {where} part of the image.")
    return (f"The model scored this lesion {score:.2f} for malignancy, so it reads as benign, "
            f"with most of its attention on the {where} part of the image.")


@lru_cache(maxsize=2)
def _cached_model(checkpoint: str, device: str) -> tuple[nn.Module, float, dict[str, Any]]:
    """Keep the weights in memory between requests."""
    return load_checkpoint(checkpoint, device=device)


def predict_image(image_path: str | Path, checkpoint: str | Path = DEFAULT_CHECKPOINT,
                  device: str = "cpu") -> dict[str, Any]:
    """Return the answer, the score, one sentence and a heat map for one image."""
    model, threshold, meta = _cached_model(str(checkpoint), device)
    image = Image.open(image_path).convert("RGB")
    batch = build_transform(train=False)(image).unsqueeze(0).to(device)

    cam_machine = GradCAM(model, model.layer4[-1])
    try:
        cam = cam_machine(batch)
    finally:
        cam_machine.close()

    with torch.no_grad():
        score = float(torch.sigmoid(model(batch)).item())

    answer = "malignant" if score >= threshold else "benign"
    heat = _overlay(image, cam)

    buffer = io.BytesIO()
    heat.save(buffer, format="PNG")
    heatmap_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    return {
        "answer": answer,
        "score": round(score, 4),
        "threshold": round(threshold, 4),
        "explanation": _explain(answer, score, cam),
        "heatmap_png_base64": heatmap_b64,
        "model": {"dataset": meta.get("dataset"), "backbone": meta.get("backbone")},
    }


def evaluate_test(checkpoint: str | Path = DEFAULT_CHECKPOINT, batch_size: int = 32,
                  device: str = "cpu") -> dict[str, Any]:
    """Run the held-out test split once, at the threshold tuned on validation."""
    from src.data import prepare
    from src.train import binary_metrics, run_epoch

    model, threshold, _ = load_checkpoint(checkpoint, device=device)
    splits, loaders = prepare(batch_size=batch_size, workers=0)
    criterion = nn.BCEWithLogitsLoss()

    _, labels, scores = run_epoch(model, loaders["test"], criterion, torch.device(device))
    metrics = binary_metrics(labels, scores, threshold)
    metrics["images"] = int(len(labels))
    metrics["lesions"] = int(splits.test["group"].nunique())
    return metrics


def main() -> None:
    """Score one image from the terminal."""
    parser = argparse.ArgumentParser(description="Score one skin lesion image.")
    parser.add_argument("image", help="path to the image")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--save-heatmap", default="heatmap.png")
    args = parser.parse_args()

    result = predict_image(args.image, args.checkpoint)
    Path(args.save_heatmap).write_bytes(base64.b64decode(result["heatmap_png_base64"]))

    print(f"answer      {result['answer']}")
    print(f"score       {result['score']} (threshold {result['threshold']})")
    print(f"explanation {result['explanation']}")
    print(f"heat map    {args.save_heatmap}")


if __name__ == "__main__":
    main()
