"""Dataset handling: Figshare-style folder layout, the report's augmentation sets, splits.

Expected layout (folder names are matched loosely, case-insensitive):

    <data-dir>/
        glioma/      *.jpg|*.png   (or gliomaTrainer/, ptr/ ... any name containing "glioma")
        meningioma/  ...
        pituitary/   ...
        no_tumor/    ...           optional fourth class

Section 5.1.1 of the report defines the two augmented sets:
  set1 (12,256 images) = original + flip up-down + mirror left-right + flip of the mirror
  set2 (15,320 images) = original + flip up-down + mirror left-right + rotate 45 deg + salt noise
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_ALIASES = {
    "glioma": ("glioma", "glio"),
    "meningioma": ("mening",),
    "pituitary": ("pituit",),
    "no_tumor": ("no_tumor", "notumor", "no tumor", "healthy"),
}


@dataclass
class ClassFolders:
    names: list[str]
    paths: dict[str, list[Path]]

    def __len__(self) -> int:
        return len(self.names)

    def total_images(self) -> int:
        return sum(len(v) for v in self.paths.values())


def discover_classes(root: Path) -> ClassFolders:
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    folders = [item for item in sorted(root.iterdir()) if item.is_dir()]
    names, paths = [], {}
    for folder in folders:
        key = folder.name.lower()
        for canonical, aliases in CLASS_ALIASES.items():
            if any(alias in key for alias in aliases):
                images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
                if images:
                    names.append(canonical)
                    paths[canonical] = images
                break
    if not names:
        raise ValueError(
            f"No class folders containing glioma/meningioma/pituitary images were found under {root}. "
            "Unzip the Figshare dataset so each tumour type has its own folder."
        )
    return ClassFolders(names=names, paths=paths)


def salt_noise(image: Image.Image, stride: int = 90) -> Image.Image:
    """Deterministic 'salt' speckle, as described for the second augmented set."""
    array = list(image.getdata())
    for index in range(0, len(array), stride):
        array[index] = 255
    out = image.copy()
    out.putdata(array)
    return out


def transform_set(set_id: str) -> list[tuple[str, callable]]:
    if set_id == "set1":
        return [
            ("identity", lambda im: im),
            ("flip_top_bottom", Image.Transpose.FLIP_TOP_BOTTOM),
            ("flip_left_right", Image.Transpose.FLIP_LEFT_RIGHT),
            ("flip_of_mirror", lambda im: im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
        ]
    if set_id == "set2":
        return [
            ("identity", lambda im: im),
            ("flip_top_bottom", Image.Transpose.FLIP_TOP_BOTTOM),
            ("flip_left_right", Image.Transpose.FLIP_LEFT_RIGHT),
            ("rotate_45", lambda im: im.rotate(45, resample=Image.BILINEAR, fillcolor=0)),
            ("salt_noise", salt_noise),
        ]
    raise ValueError(f"Unknown augmentation set {set_id!r}; expected 'set1' or 'set2'.")


def parse_partition(text: str) -> tuple[float, float, float]:
    try:
        train, val, test = (float(part) for part in text.split("-"))
    except ValueError as exc:
        raise ValueError("Partition must look like '70-15-15' or '60-20-20'.") from exc
    total = train + val + test
    if abs(total - 100) > 1e-6 or min(train, val, test) <= 0:
        raise ValueError(f"Partition {text!r} must add up to 100 with all parts positive.")
    return train / total, val / total, test / total


def stratified_split(
    items: list[tuple[Path, int, str]], classes: list[str], partition: str, seed: int = 7
) -> dict[str, list[tuple[Path, int, str]]]:
    train_ratio, val_ratio, test_ratio = parse_partition(partition)
    rng = random.Random(seed)
    buckets: dict[str, list] = {"train": [], "validation": [], "test": []}
    for class_index in range(len(classes)):
        group = [item for item in items if item[1] == class_index]
        rng.shuffle(group)
        n = len(group)
        train_end = max(1, round(n * train_ratio))
        val_end = train_end + max(1, round(n * val_ratio))
        buckets["train"].extend(group[:train_end])
        buckets["validation"].extend(group[train_end:val_end])
        buckets["test"].extend(group[val_end:])
    for key in buckets:
        rng.shuffle(buckets[key])
    return buckets


class MRISamples(torch.utils.data.Dataset):
    """Loads one slice, applies the augmentation recorded on the item, resizes and scales to [0, 1]."""

    def __init__(self, items: list[tuple[Path, int, str]], input_size: int) -> None:
        self.items = items
        self.input_size = input_size
        self.operations = {name: op for name, op in transform_set("set1") + transform_set("set2")}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        path, label, transform_name = self.items[index]
        with Image.open(path) as handle:
            image = handle.convert("L")
        operation = self.operations[transform_name]
        image = operation(image) if callable(operation) else image.transpose(operation)
        image = image.resize((self.input_size, self.input_size), Image.BILINEAR)
        tensor = torch.from_numpy(np.asarray(image, dtype="float32") / 255.0)
        return tensor.unsqueeze(0), label, index


def image_units(classes: ClassFolders) -> list[tuple[Path, int, str]]:
    """One entry per source image; augmentation is applied later, to the training split only."""
    return [
        (path, class_index, "identity")
        for class_index, class_name in enumerate(classes.names)
        for path in classes.paths[class_name]
    ]


def expand(units: list[tuple[Path, int, str]], set_id: str | None) -> list[tuple[Path, int, str]]:
    if set_id is None:
        return list(units)
    names = [name for name, _ in transform_set(set_id)]
    return [(path, class_index, name) for path, class_index, _ in units for name in names]
