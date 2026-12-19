"""Load HAM10000, fold the seven labels into two answers, and split by lesion.

The dataset is HAM10000, mirrored on the Hugging Face Hub as
``marmal88/skin_cancer``. It holds 10,015 dermoscopic images of 7,470 lesions;
several images can belong to the same lesion, so every split is made by
``lesion_id`` and never by image.
"""

from __future__ import annotations

import gc
import io
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

HF_DATASET = "marmal88/skin_cancer"
IMAGE_SIZE = 224
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
SEED = 42

# The one constant that decides the two answers.
# 1 = malignant, 0 = benign.
DX_TO_BINARY: dict[str, int] = {
    "melanoma": 1,
    "basal_cell_carcinoma": 1,
    "actinic_keratoses": 1,
    "benign_keratosis_like_lesions": 0,
    "dermatofibroma": 0,
    "melanocytic_nevi": 0,
    "vascular_lesions": 0,
}


@dataclass(frozen=True)
class Splits:
    """The three data frames, already labelled and disjoint by lesion."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def to_pil(value: object) -> Image.Image:
    """Turn whatever the dataset hands back into a PIL image.

    ``datasets`` can return the image column as a PIL image, as raw bytes, or
    as a ``{"bytes": ..., "path": ...}`` record depending on the format it read.
    """
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        payload = value.get("bytes")
        if payload is not None:
            return Image.open(io.BytesIO(payload))
        path = value.get("path")
        if path:
            return Image.open(path)
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(value)))
    return Image.open(value)


def _normalise(dx: str) -> str:
    """Make a raw HAM10000 label match the keys in DX_TO_BINARY."""
    return dx.strip().lower().replace("-", "_").replace(" ", "_")


_DATAFRAME: pd.DataFrame | None = None
_DATASETS: dict[str, object] = {}
SPLIT_NAMES = ("train", "validation", "test")


def load_dataframe() -> pd.DataFrame:
    """Download HAM10000 once and return one row per image.

    Only the metadata goes into pandas. The pixels stay in the Hugging Face
    arrow files, which are memory mapped, so ten thousand images do not have to
    sit in RAM at once; ``get_image`` reads one row when it is needed.
    """
    global _DATAFRAME
    if _DATAFRAME is not None:
        return _DATAFRAME

    from datasets import load_dataset

    ds = load_dataset(HF_DATASET)
    frames = []
    for split in SPLIT_NAMES:
        if split not in ds:
            continue
        table = ds[split]
        keep = [name for name in table.column_names if name != "image"]
        part = table.select_columns(keep).to_pandas()
        part["split"] = split
        part["idx"] = np.arange(len(part))
        frames.append(part)
        _DATASETS[split] = table

    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset="image_id")
    del frames
    gc.collect()

    df["dx"] = df["dx"].map(_normalise)
    unknown = sorted(set(df["dx"]) - set(DX_TO_BINARY))
    if unknown:
        raise ValueError(f"unmapped labels in dx: {unknown}")

    df["label"] = df["dx"].map(DX_TO_BINARY).astype(int)
    df["group"] = df["lesion_id"].fillna(df["image_id"])
    _DATAFRAME = df[["image_id", "group", "dx", "label", "split", "idx"]]
    return _DATAFRAME


def get_image(row: pd.Series | dict) -> Image.Image:
    """Open one row's pixels as a PIL image, read from the arrow file."""
    split = row["split"]
    table = _DATASETS.get(split)
    if table is None:
        raise KeyError(f"unknown split {split!r}; call load_dataframe() first")
    return to_pil(table[int(row["idx"])]["image"]).convert("RGB")


def group_split(df: pd.DataFrame, seed: int = SEED) -> Splits:
    """Split 70/15/15 by lesion so one lesion never lands in two splits."""
    groups = np.array(sorted(df["group"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)

    n = len(groups)
    n_train = int(SPLIT_FRACTIONS[0] * n)
    n_val = int(SPLIT_FRACTIONS[1] * n)

    train_groups = set(groups[:n_train])
    val_groups = set(groups[n_train:n_train + n_val])
    test_groups = set(groups[n_train + n_val:])

    assert not train_groups & val_groups, "a lesion appears in train and val"
    assert not train_groups & test_groups, "a lesion appears in train and test"
    assert not val_groups & test_groups, "a lesion appears in val and test"

    pick = lambda g: df[df["group"].isin(g)].reset_index(drop=True)
    return Splits(train=pick(train_groups), val=pick(val_groups), test=pick(test_groups))


class LesionDataset(Dataset):
    """A list of HAM10000 rows as tensors."""

    def __init__(self, df: pd.DataFrame, train: bool = False) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = build_transform(train)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[index]
        return self.transform(get_image(row)), int(row["label"])


def build_transform(train: bool) -> transforms.Compose:
    """Augment while training, resize only when evaluating."""
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def build_loaders(splits: Splits, batch_size: int = 32, workers: int = 2) -> dict[str, DataLoader]:
    """One loader per split."""
    return {
        "train": DataLoader(LesionDataset(splits.train, train=True), batch_size=batch_size,
                            shuffle=True, num_workers=workers, drop_last=True),
        "val": DataLoader(LesionDataset(splits.val), batch_size=batch_size,
                          shuffle=False, num_workers=workers),
        "test": DataLoader(LesionDataset(splits.test), batch_size=batch_size,
                           shuffle=False, num_workers=workers),
    }


def class_counts(df: pd.DataFrame) -> tuple[int, int]:
    """(negatives, positives) for the weighted loss."""
    positives = int(df["label"].sum())
    return len(df) - positives, positives


def describe(splits: Splits) -> str:
    """A short text summary used by the notebook."""
    lines = []
    for name in ("train", "val", "test"):
        part: pd.DataFrame = getattr(splits, name)
        pos = int(part["label"].sum())
        lines.append(
            f"{name:5s} images={len(part):5d} lesions={part['group'].nunique():5d} "
            f"malignant={pos:4d} ({pos / max(len(part), 1):.1%})"
        )
    return "\n".join(lines)


def prepare(seed: int = SEED, batch_size: int = 32, workers: int = 2) -> tuple[Splits, dict[str, DataLoader]]:
    """Download, label, split and wrap in loaders."""
    df = load_dataframe()
    splits = group_split(df, seed=seed)
    return splits, build_loaders(splits, batch_size=batch_size, workers=workers)
