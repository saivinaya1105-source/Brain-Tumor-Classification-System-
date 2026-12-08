"""The two CNN architectures described in section 5.2 of the project report.

Model 1 - 16 layers, 128 x 128 x 1 input.
Model 2 - 25 layers, 227 x 227 x 1 input.

ReLU layers stay out-of-place so Grad-CAM backward hooks can attach.

The report draws its layer lists in MATLAB figures, so these modules rebuild the described
pattern (3x3 convolutions with ReLU, max-pooling with stride 2, then fully connected + ReLU,
dropout 0.5, fully connected + ReLU, dropout 0.5, fully connected + softmax, classification).
Layers are counted the way MATLAB's layer graph counts them: the image input layer is not
included, and the softmax plus classification pair is a single entry. ``layer_inventory()``
returns the actual list so the 16 and 25 claims can be checked instead of trusted.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

# (kind, in_channels, out_channels, stride) specifications for the convolutional trunk.
FEATURE_SPECS: dict[str, list[tuple]] = {
    "cnn16": [
        ("conv", 1, 32, 1), ("relu",), ("conv", 32, 32, 1), ("relu",), ("pool",),
        ("conv", 32, 64, 1), ("relu",), ("pool",),
    ],
    "cnn25": [
        ("conv", 1, 32, 1), ("relu",), ("conv", 32, 32, 1), ("relu",), ("pool",),
        ("conv", 32, 64, 1), ("relu",), ("conv", 64, 64, 1), ("relu",), ("pool",),
        ("conv", 64, 128, 1), ("relu",), ("conv", 128, 128, 1), ("relu",), ("pool",),
        ("conv", 128, 256, 2), ("relu",),
    ],
}
HEAD_WIDTH = 256


@dataclass
class LayerInventory:
    arch: str
    input_size: int
    layers: list[str]

    @property
    def count(self) -> int:
        return len(self.layers)


def _spatial_after(specs: list[tuple], size: int) -> tuple[int, int]:
    channels, spatial = 1, size
    for spec in specs:
        if spec[0] == "conv":
            channels = spec[2]
            if spec[3] == 2:
                spatial = (spatial - 2) // 2 + 1
        elif spec[0] == "pool":
            spatial = spatial // 2
    return channels, spatial


class BrainCNN(nn.Module):
    def __init__(self, arch: str, num_classes: int = 3, input_size: int | None = None) -> None:
        super().__init__()
        if arch not in FEATURE_SPECS:
            raise ValueError(f"Unknown architecture {arch!r}; expected one of {sorted(FEATURE_SPECS)}.")
        self.arch = arch
        self.num_classes = num_classes
        self.input_size = input_size or ARCH_INPUT_SIZES[arch]

        specs = FEATURE_SPECS[arch]
        features: list[nn.Module] = []
        for spec in specs:
            if spec[0] == "conv":
                _, in_channels, out_channels, stride = spec
                features.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1))
            elif spec[0] == "relu":
                features.append(nn.ReLU())
            else:
                features.append(nn.MaxPool2d(kernel_size=2, stride=2))

        channels, spatial = _spatial_after(specs, self.input_size)
        flat = channels * spatial * spatial
        self.flat_size = flat
        head: list[nn.Module] = [
            nn.Flatten(),
            nn.Linear(flat, HEAD_WIDTH),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(HEAD_WIDTH, HEAD_WIDTH),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(HEAD_WIDTH, num_classes),
            nn.Softmax(dim=1) if num_classes > 1 else nn.Identity(),
        ]

        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(*head)
        self._last_conv = next(m for m in reversed(list(self.features.modules())) if isinstance(m, nn.Conv2d))

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Pre-softmax scores; used for the training loss."""
        return self.classifier[: len(self.classifier) - 1](self.features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits plus the final convolutional activation map, for Grad-CAM explanations."""
        captured: dict[str, torch.Tensor] = {}

        def capture(module: nn.Module, _: object, output: torch.Tensor) -> None:
            captured["value"] = output

        handle = self._last_conv.register_forward_hook(capture)
        try:
            logits = self.forward_logits(x)
        finally:
            handle.remove()
        return logits, captured["value"]

    def layer_inventory(self) -> LayerInventory:
        names: list[str] = []
        for spec in FEATURE_SPECS[self.arch]:
            if spec[0] == "conv":
                names.append(f"convolution 3x3, {spec[1]}->{spec[2]}, stride {spec[3]}")
            elif spec[0] == "relu":
                names.append("ReLU")
            else:
                names.append("max-pooling 2x2, stride 2")
        names += [
            f"fully connected {self.flat_size}->{HEAD_WIDTH}",
            "ReLU",
            "dropout 0.5",
            f"fully connected {HEAD_WIDTH}->{HEAD_WIDTH}",
            "ReLU",
            "dropout 0.5",
            f"fully connected {HEAD_WIDTH}->{self.num_classes}",
            "softmax + classification",
        ]
        return LayerInventory(self.arch, self.input_size, names)


ARCH_INPUT_SIZES = {"cnn16": 128, "cnn25": 227}


def build_model(arch: str, num_classes: int = 3, input_size: int | None = None) -> BrainCNN:
    return BrainCNN(arch, num_classes=num_classes, input_size=input_size)


def describe(arch: str, num_classes: int = 3) -> dict:
    model = build_model(arch, num_classes)
    inventory = model.layer_inventory()
    return {
        "arch": arch,
        "input_size": inventory.input_size,
        "layer_count": inventory.count,
        "layer_list": inventory.layers,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
    }
