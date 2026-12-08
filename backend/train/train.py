"""Train one of the report's CNN architectures on the Figshare brain MRI dataset.

Examples
--------
Reproduce the best configuration of the report (Model 2, Adam, 15,320 images, 70-15-15):

    python train/train.py --data-dir ~/data/brain_mri --arch cnn25 --optimizer adam \\
        --augment set2 --partition 70-15-15 --epochs 30

Quick plumbing check on a small subset:

    python train/train.py --data-dir ~/data/brain_mri --arch cnn16 --epochs 1 --limit-per-class 40

The checkpoint lands in backend/checkpoints/<name>.pt together with a .json sidecar holding
validation/testing accuracy, per-class accuracy and the confusion matrix. Start the API and it
switches from the demo predictor to this model automatically.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from app import config
from train.dataset import (
    MRISamples,
    expand,
    image_units,
    discover_classes,
    stratified_split,
    transform_set,
)
from train.models import ARCH_INPUT_SIZES, build_model, describe

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True, type=Path, help="Folder containing one sub-directory per tumour class.")
    parser.add_argument("--arch", choices=("cnn16", "cnn25"), default="cnn25")
    parser.add_argument("--optimizer", choices=("adam", "sgdm"), default="adam")
    parser.add_argument("--augment", choices=("set1", "set2", "none"), default="set2")
    parser.add_argument("--partition", default="70-15-15", help="e.g. 70-15-15 or 60-20-20 (train-val-test).")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate used in the report (1e-4).")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit-per-class", type=int, default=0, help="Keep at most N source images per class (0 = all).")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto", help="auto, cpu or mps")
    parser.add_argument("--out-name", default=None, help="Checkpoint basename without .pt (default: arch-optimizer-augment).")
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_optimizer(name: str, model: torch.nn.Module, lr: float) -> object:
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)


def build_loaders(args: argparse.Namespace, classes, device: torch.device) -> dict[str, DataLoader]:
    units = image_units(classes)
    if args.limit_per_class:
        trimmed = {}
        for path, label, name in units:
            trimmed.setdefault(label, []).append((path, label, name))
        units = [item for group in trimmed.values() for item in group[: args.limit_per_class]]

    buckets = stratified_split(units, classes.names, args.partition, seed=args.seed)
    augment_name = None if args.augment == "none" else args.augment
    input_size = ARCH_INPUT_SIZES[args.arch]
    loaders = {}
    for split, items in buckets.items():
        dataset = MRISamples(expand(items, augment_name if split == "train" else None), input_size)
        loaders[split] = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=args.workers,
            drop_last=False,
        )
    return loaders


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device, class_names: list[str]) -> dict:
    model.eval()
    count = len(class_names)
    confusion = np.zeros((count, count), dtype=np.int64)
    loss_total = 0.0
    batches = 0
    criterion = torch.nn.CrossEntropyLoss()

    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model.forward_logits(images)
        loss_total += float(criterion(logits, labels).item())
        batches += 1
        predictions = logits.argmax(dim=1).cpu().numpy()
        targets = labels.cpu().numpy()
        for target, prediction in zip(targets, predictions):
            confusion[target, prediction] += 1

    total = confusion.sum()
    correct = np.trace(confusion)
    per_class = {}
    for index, name in enumerate(class_names):
        true_positive = confusion[index, index]
        condition_positive = confusion[index, :].sum()
        condition_negative = total - condition_positive
        predicted_positive = confusion[:, index].sum()
        true_negative = condition_negative - (predicted_positive - true_positive)
        per_class[name] = {
            "accuracy": round(100.0 * true_positive / condition_positive, 2) if condition_positive else 0.0,
            "precision": round(100.0 * true_positive / predicted_positive, 2) if predicted_positive else 0.0,
            "sensitivity": round(100.0 * true_positive / condition_positive, 2) if condition_positive else 0.0,
            "specificity": round(100.0 * true_negative / condition_negative, 2) if condition_negative else 0.0,
            "support": int(condition_positive),
        }

    return {
        "samples": int(total),
        "accuracy": round(100.0 * correct / total, 2) if total else 0.0,
        "loss": round(loss_total / max(batches, 1), 5),
        "confusion_matrix": confusion.tolist(),
        "confusion_layout": {"rows": "actual class", "columns": "predicted class", "order": class_names},
        "per_class": per_class,
    }


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    set_seed(args.seed)
    device = pick_device(args.device)

    classes = discover_classes(args.data_dir)
    print(f"Classes: {classes.names} - {classes.total_images()} source images")
    print(f"Architecture: {json.dumps(describe(args.arch, len(classes.names)), indent=2)[:400]}")

    model = build_model(args.arch, num_classes=len(classes.names)).to(device)
    optimizer = make_optimizer(args.optimizer, model, args.lr)
    criterion = torch.nn.CrossEntropyLoss()
    loaders = build_loaders(args, classes, device)
    print(
        f"Splits: train={len(loaders['train'].dataset)} val={len(loaders['validation'].dataset)} "
        f"test={len(loaders['test'].dataset)} on {device}"
    )

    history = []
    best_accuracy, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, seen, started = 0.0, 0, time.perf_counter()
        for images, labels, _ in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_logits(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * images.size(0)
            seen += images.size(0)

        validation = evaluate(model, loaders["validation"], device, classes.names)
        elapsed = time.perf_counter() - started
        history.append(
            {"epoch": epoch, "train_loss": round(running / max(seen, 1), 5), "validation_accuracy": validation["accuracy"], "seconds": round(elapsed, 1)}
        )
        print(f"epoch {epoch:3d}/{args.epochs}  train_loss {running / max(seen, 1):.5f}  val_acc {validation['accuracy']:.2f}%  ({elapsed:.1f}s)")
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    testing = evaluate(model, loaders["test"], device, classes.names)
    validation = evaluate(model, loaders["validation"], device, classes.names)

    metrics = {
        "validation_accuracy": validation["accuracy"],
        "testing_accuracy": testing["accuracy"],
        "validation": validation,
        "testing": testing,
        "history": history,
        "reference": {
            "report_model": "Model 1 (16 layers)" if args.arch == "cnn16" else "Model 2 (25 layers)",
            "report_partition": args.partition,
            "report_optimizer": args.optimizer.upper(),
            "note": "Tables II and III of the project report give the MATLAB reference accuracies for this configuration.",
        },
    }

    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    name = args.out_name or f"{args.arch}-{args.optimizer}-{args.augment}-{args.partition}"
    checkpoint = config.CHECKPOINT_DIR / f"{name}.pt"
    torch.save(
        {
            "arch": args.arch,
            "state_dict": best_state or model.state_dict(),
            "input_size": ARCH_INPUT_SIZES[args.arch],
            "classes": classes.names,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hyperparameters": {
                "optimizer": args.optimizer,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "augment": args.augment,
                "partition": args.partition,
                "seed": args.seed,
                "augmentation_factors": {key: len(transform_set(key)) for key in ("set1", "set2")},
            },
            "metrics": metrics,
        },
        checkpoint,
    )
    sidecar = checkpoint.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "arch": args.arch,
                "input_size": ARCH_INPUT_SIZES[args.arch],
                "classes": classes.names,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "metrics": metrics,
            },
            indent=2,
        )
    )
    print(f"\nValidation accuracy {metrics['validation_accuracy']:.2f}% | testing accuracy {metrics['testing_accuracy']:.2f}%")
    print(f"Checkpoint: {checkpoint}\nMetrics:    {sidecar}")
    return metrics


if __name__ == "__main__":
    main()
