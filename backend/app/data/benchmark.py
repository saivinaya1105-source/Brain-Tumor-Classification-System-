"""Numbers transcribed from the project report ("CNN based MRI brain tumour identification").

Table I (dataset), Table II (15,320 images) and Table III (12,256 images) are reproduced as
published. The report shows its confusion matrices only as figures, so no cell counts are
invented here; the per-class accuracies that the text does state are provided instead.
"""

from __future__ import annotations

from typing import Any

CLASS_ORDER = ["meningioma", "glioma", "pituitary"]

DATASET: dict[str, Any] = {
    "source": "Figshare - T1-weighted brain MRI, 233 patients",
    "report_reference": "Section 5.1.1 / Table I",
    "original_images": 3064,
    "patients": 233,
    "classes": [
        {"name": "meningioma", "patients": 82, "slices": 708, "origin": "Formed from the meninges surrounding the brain and spinal cord."},
        {"name": "glioma", "patients": 91, "slices": 1426, "origin": "Formed around the glial cells inside the brain and spine; roughly one third of brain tumours."},
        {"name": "pituitary", "patients": 60, "slices": 930, "origin": "Formed around the pituitary glands in the brain."},
    ],
    "augmented_sets": [
        {
            "id": "set1",
            "images": 12256,
            "factor": 4,
            "transforms": ["original", "flip up-down", "mirror left-right", "flip of the mirrored image"],
        },
        {
            "id": "set2",
            "images": 15320,
            "factor": 5,
            "transforms": ["original", "flip up-down", "mirror left-right", "rotate 45 degrees", "salt noise"],
        },
    ],
    "partitions": ["70-15-15 (train-val-test)", "60-20-20 (train-val-test)"],
}

MODELS: list[dict[str, Any]] = [
    {
        "id": "cnn16",
        "label": "Model 1 - 16 layers",
        "layers": 16,
        "input": "128 x 128 x 1",
        "batch_size": 64,
        "learning_rate": 1e-4,
        "summary": "Four convolution blocks (3x3 convolutions with ReLU, max-pooling with stride 2), then fully connected + ReLU, dropout 0.5, fully connected + ReLU, dropout 0.5, fully connected + softmax and the classification layer.",
        "best_testing_accuracy": 64.5,
        "best_validation_accuracy": 74.8,
    },
    {
        "id": "cnn25",
        "label": "Model 2 - 25 layers",
        "layers": 25,
        "input": "227 x 227 x 1",
        "batch_size": 64,
        "learning_rate": 1e-4,
        "summary": "Deeper variant of the same building blocks (extra convolution layers per block) applied to 227x227 slices. Not used for MRI images before this work.",
        "best_testing_accuracy": 84.3,
        "best_validation_accuracy": 87.7,
    },
]

OPTIMIZERS: list[dict[str, str]] = [
    {"id": "adam", "label": "Adam", "note": "Adaptive per-parameter learning rates; produced the better results in every configuration of the report."},
    {"id": "sgdm", "label": "SGDM", "note": "Stochastic gradient descent with momentum; updates weights against the loss gradient."},
]

ACCURACY_RUNS: list[dict[str, Any]] = [
    # Table II - dataset containing 15,320 MRI images.
    {"dataset": "set2", "images": 15320, "partition": "70-15-15", "model": 2, "optimizer": "SGDM", "epochs": 50, "validation": 80.7, "testing": 77.3},
    {"dataset": "set2", "images": 15320, "partition": "70-15-15", "model": 2, "optimizer": "Adam", "epochs": 30, "validation": 87.7, "testing": 84.3},
    {"dataset": "set2", "images": 15320, "partition": "70-15-15", "model": 1, "optimizer": "SGDM", "epochs": 50, "validation": 74.4, "testing": 60.9},
    {"dataset": "set2", "images": 15320, "partition": "70-15-15", "model": 1, "optimizer": "Adam", "epochs": 50, "validation": 74.4, "testing": 63.1},
    {"dataset": "set2", "images": 15320, "partition": "60-20-20", "model": 2, "optimizer": "SGDM", "epochs": 50, "validation": 77.8, "testing": 71.9},
    {"dataset": "set2", "images": 15320, "partition": "60-20-20", "model": 2, "optimizer": "Adam", "epochs": 30, "validation": 80.6, "testing": 75.4},
    {"dataset": "set2", "images": 15320, "partition": "60-20-20", "model": 1, "optimizer": "SGDM", "epochs": 50, "validation": 72.4, "testing": 60.4},
    {"dataset": "set2", "images": 15320, "partition": "60-20-20", "model": 1, "optimizer": "Adam", "epochs": 50, "validation": 72.2, "testing": 62.3},
    # Table III - dataset containing 12,256 MRI images.
    {"dataset": "set1", "images": 12256, "partition": "70-15-15", "model": 2, "optimizer": "SGDM", "epochs": 40, "validation": 78.3, "testing": 76.1},
    {"dataset": "set1", "images": 12256, "partition": "70-15-15", "model": 2, "optimizer": "Adam", "epochs": 50, "validation": 85.0, "testing": 79.7},
    {"dataset": "set1", "images": 12256, "partition": "70-15-15", "model": 1, "optimizer": "SGDM", "epochs": 50, "validation": 73.4, "testing": 63.8},
    {"dataset": "set1", "images": 12256, "partition": "70-15-15", "model": 1, "optimizer": "Adam", "epochs": 50, "validation": 74.8, "testing": 63.8},
    {"dataset": "set1", "images": 12256, "partition": "60-20-20", "model": 2, "optimizer": "SGDM", "epochs": 50, "validation": 78.3, "testing": 72.6},
    {"dataset": "set1", "images": 12256, "partition": "60-20-20", "model": 2, "optimizer": "Adam", "epochs": 50, "validation": 80.3, "testing": 73.3},
    {"dataset": "set1", "images": 12256, "partition": "60-20-20", "model": 1, "optimizer": "SGDM", "epochs": 50, "validation": 72.2, "testing": 64.5},
    {"dataset": "set1", "images": 12256, "partition": "60-20-20", "model": 1, "optimizer": "Adam", "epochs": 50, "validation": 73.7, "testing": 62.2},
]

# Stated in section 6.9.1 for Model 1 on 12,256 images (60-20-20, Adam).
MODEL1_CLASS_ACCURACY_12256 = {"meningioma": 46.3, "glioma": 72.6, "pituitary": 82.0}

# Stated in section 6.10 for Model 2 with the Adam optimizer, 70-15-15.
PER_CLASS_ACCURACY = {
    "set2": {  # 15,320 images
        "validation": {"meningioma": 73.2, "glioma": 88.3, "pituitary": 97.7},
        "testing": {"meningioma": 66.4, "glioma": 85.1, "pituitary": 96.5},
    },
    "set1": {  # 12,256 images
        "validation": {"meningioma": 76.4, "glioma": 81.3, "pituitary": 97.1},
        "testing": {"meningioma": 70.8, "glioma": 73.8, "pituitary": 95.7},
    },
}

METRIC_DEFINITIONS = [
    {"name": "Accuracy", "formula": "(TP + TN) / (TP + TN + FP + FN)", "source": "Section 6.5"},
    {"name": "Precision", "formula": "TP / (TP + FP)", "source": "Section 6.6"},
    {"name": "Sensitivity", "formula": "TP / (TP + FN)", "source": "Section 6.7"},
    {"name": "Specificity", "formula": "TN / (FP + TN)", "source": "Section 6.8"},
]

LITERATURE = [
    {"authors": "Sultan, Salem & Al-Atabany (2019)", "method": "Deep neural network, 16 layers", "accuracy": 96.13, "note": "Report section 2.1 / IV - highest published figure cited by the report."},
    {"authors": "Kumar, Dabas & Godara (2017)", "method": "Hybrid approach separating benign from malignant", "accuracy": None, "note": "Reduces human error and shortens classification."},
    {"authors": "Anjali & Priya (2017)", "method": "Segmentation + median filter + texture features", "accuracy": None, "note": "Multi-stage tumour region extraction."},
    {"authors": "Zacharaki (2009)", "method": "MRI texture and shape features", "accuracy": None, "note": "Pre-deep-learning baseline cited in the report."},
]

CONCLUSION_POINTS = [
    "Maximum validation and testing accuracy on the 15,320-image set: 87.7% and 84.3% (Model 2, Adam, 30 epochs, 70-15-15).",
    "Maximum validation and testing accuracy on the 12,256-image set: 85% and 79.7% (Model 2, Adam, 50 epochs, 70-15-15).",
    "The 25-layer network beats the 16-layer network in every configuration tested.",
    "Adam outperforms SGDM because of its adaptive per-parameter learning rate.",
    "Increasing the sample size from 12,256 to 15,320 images added 2.7% validation and 4.6% testing accuracy for Model 2.",
]


def payload() -> dict[str, Any]:
    return {
        "class_order": CLASS_ORDER,
        "dataset": DATASET,
        "models": MODELS,
        "optimizers": OPTIMIZERS,
        "accuracy_runs": ACCURACY_RUNS,
        "per_class_accuracy": PER_CLASS_ACCURACY,
        "model1_class_accuracy": MODEL1_CLASS_ACCURACY_12256,
        "metric_definitions": METRIC_DEFINITIONS,
        "literature": LITERATURE,
        "conclusion_points": CONCLUSION_POINTS,
        "note": "Confusion matrices are published as figures in the report, so per-class accuracies are shown instead of invented cell counts.",
    }
