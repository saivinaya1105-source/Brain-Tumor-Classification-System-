"""Preflight check for an MRI dataset folder: what the trainer will actually see.

    python train/check_dataset.py ~/Downloads/Training

Reports per-class image counts and prints the --data-dir argument that train.py needs.
Useful because the Figshare archive nests the images (Training/Glioma/glioma/*.jpg) and the
trainer expects the class folders to sit directly inside --data-dir.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train.dataset import CLASS_ALIASES, IMAGE_SUFFIXES, discover_classes  # noqa: E402


def canonical(name: str) -> str | None:
    key = name.lower()
    for label, aliases in CLASS_ALIASES.items():
        if any(alias in key for alias in aliases):
            return label
    return None


def scan(root: Path, max_depth: int = 4) -> dict[str, list[Path]]:
    """Class folder paths anywhere under root, keyed by canonical class name."""
    found: dict[str, list[Path]] = defaultdict(list)
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        folder, depth = stack.pop()
        if depth > max_depth:
            continue
        try:
            children = [item for item in sorted(folder.iterdir()) if item.is_dir()]
        except (PermissionError, NotADirectoryError):
            continue
        matched = [child for child in children if canonical(child.name)]
        if matched:
            for child in matched:
                found[canonical(child.name)].append(child)
            continue  # class folders are leaves for our purposes; do not descend into them
        stack.extend((child, depth + 1) for child in children)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a brain MRI dataset folder")
    parser.add_argument("path", help="Folder to inspect, e.g. the unzipped dataset")
    args = parser.parse_args()

    root = Path(args.path).expanduser().resolve()
    if not root.exists():
        print(f"Not found: {root}")
        return 1

    print(f"Scanning {root}\n")
    nested = scan(root)
    if not nested:
        print("No glioma / meningioma / pituitary / no_tumor folders within 4 levels.")
        return 1

    for label in ("glioma", "meningioma", "pituitary", "no_tumor"):
        folders = nested.get(label)
        if not folders:
            continue
        images = sum(
            1 for f in folders for p in f.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
        )
        print(f"  {label:<11} {images:>6} images in {len(folders)} folder(s): {folders[0]}")

    # The trainer only looks one level deep, so tell the user which parent to pass.
    parents = {folder.parent for folders in nested.values() for folder in folders}
    usable = next((p for p in parents if _works(p)), None)
    print()
    if usable:
        try:
            classes = discover_classes(usable)
            print(f"Ready. --data-dir {usable}")
            print(f"  {classes.total_images()} images across {len(classes.names)} classes: {', '.join(classes.names)}")
        except ValueError as error:
            print(f"Unexpected: {error}")
    else:
        print("Class folders do not share a single parent, so move them under one directory:")
        for label, folders in sorted(nested.items()):
            for folder in folders:
                print(f"  mkdir -p dataset/{label} && mv \"{folder}\"/* dataset/{label}/")
        print("Then run:  --data-dir dataset")
    return 0


def _works(path: Path) -> bool:
    try:
        return len(discover_classes(path).names) >= 2
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
