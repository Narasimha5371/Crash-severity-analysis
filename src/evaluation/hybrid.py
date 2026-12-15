"""Validation-selected soft-voting ensemble evaluation and checkpoint creation."""

import itertools
import json
import logging
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from ..data.dataset import get_dataloaders
from ..models.factory import build_model
from ..models.hybrid import ProbabilityEnsemble

logger = logging.getLogger(__name__)


def _collect_predictions(model, data_loader, device):
    model.eval()
    probabilities = []
    labels = []
    with torch.inference_mode():
        for images, targets in data_loader:
            outputs = model(images.to(device))
            probabilities.append(torch.softmax(outputs, dim=1).cpu().numpy())
            labels.append(targets.numpy())
    return np.concatenate(probabilities), np.concatenate(labels)


def _metrics(probabilities, labels):
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2]).tolist(),
    }


def _ensemble_probabilities(member_probabilities, families):
    return np.mean([member_probabilities[family] for family in families], axis=0)


def run_hybrid_evaluation(
    config: dict,
    checkpoint_dir: str = "checkpoints",
    output_dir: str = "reports"
) -> dict:
    """Select a small ensemble on validation data and report held-out test accuracy."""
    data_config = config["data"]
    train_config = config["training"]
    _, val_loader, test_loader, _ = get_dataloaders(
        image_dir=data_config.get("image_dir"),
        batch_size=train_config.get("batch_size", 16),
        num_workers=train_config.get("num_workers", 0),
        external_image_dir=data_config.get("external_image_dir")
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validation_probabilities = {}
    test_probabilities = {}
    model_configs = {}
    validation_labels = None
    test_labels = None

    for family in ("cnn", "vit", "swin", "maxvit"):
        checkpoint_path = os.path.join(checkpoint_dir, f"{family}_best.pt")
        if not os.path.isfile(checkpoint_path):
            logger.warning("Skipping %s: checkpoint not found at %s", family, checkpoint_path)
            continue

        model_config = config.get("models", {}).get(family, {})
        model = build_model(
            family,
            num_classes=train_config.get("num_classes", 3),
            pretrained=False,
            model_name=model_config.get("name"),
            model_kwargs=model_config.get("kwargs")
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        val_probs, current_val_labels = _collect_predictions(model, val_loader, device)
        test_probs, current_test_labels = _collect_predictions(model, test_loader, device)
        if validation_labels is None:
            validation_labels = current_val_labels
            test_labels = current_test_labels
        elif not np.array_equal(validation_labels, current_val_labels) or not np.array_equal(
            test_labels, current_test_labels
        ):
            raise RuntimeError("Model prediction runs produced inconsistent dataset ordering.")

        validation_probabilities[family] = val_probs
        test_probabilities[family] = test_probs
        model_configs[family] = {
            "name": model_config.get("name"),
            "kwargs": model_config.get("kwargs", {}),
        }
        logger.info("%s validation metrics: %s", family, _metrics(val_probs, validation_labels))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(validation_probabilities) < 2:
        raise RuntimeError("Hybrid evaluation requires at least two trained model checkpoints.")

    single_model_metrics = {
        family: _metrics(probabilities, validation_labels)
        for family, probabilities in validation_probabilities.items()
    }
    top_families = sorted(
        validation_probabilities,
        key=lambda family: (
            single_model_metrics[family]["accuracy"],
            single_model_metrics[family]["macro_f1"]
        ),
        reverse=True
    )[:min(3, len(validation_probabilities))]

    candidates = []
    for size in range(2, len(top_families) + 1):
        for families in itertools.combinations(top_families, size):
            metrics = _metrics(
                _ensemble_probabilities(validation_probabilities, families),
                validation_labels
            )
            candidates.append((families, metrics))

    selected_families, selected_validation_metrics = max(
        candidates,
        key=lambda candidate: (
            candidate[1]["accuracy"],
            candidate[1]["macro_f1"],
            -len(candidate[0])
        )
    )
    weights = [1.0 / len(selected_families)] * len(selected_families)
    selected_test_probabilities = _ensemble_probabilities(
        test_probabilities,
        selected_families
    )
    test_metrics = _metrics(selected_test_probabilities, test_labels)

    selected_models = []
    for family in selected_families:
        model_config = config.get("models", {}).get(family, {})
        selected_model = build_model(
            family,
            num_classes=train_config.get("num_classes", 3),
            pretrained=False,
            model_name=model_config.get("name"),
            model_kwargs=model_config.get("kwargs")
        )
        member_checkpoint = torch.load(
            os.path.join(checkpoint_dir, f"{family}_best.pt"),
            map_location="cpu"
        )
        selected_model.load_state_dict(member_checkpoint["model_state_dict"])
        selected_models.append(selected_model)
    hybrid_model = ProbabilityEnsemble(selected_models, weights, list(selected_families))

    os.makedirs(checkpoint_dir, exist_ok=True)
    hybrid_checkpoint_path = os.path.join(checkpoint_dir, "hybrid_best.pt")
    torch.save({
        "model_type": "probability_ensemble",
        "model_families": list(selected_families),
        "weights": weights,
        "model_configs": {family: model_configs[family] for family in selected_families},
        "num_classes": train_config.get("num_classes", 3),
        "state_dict": hybrid_model.state_dict(),
        "validation_metrics": selected_validation_metrics,
        "test_metrics": test_metrics,
    }, hybrid_checkpoint_path)

    report = {
        "selected_models": list(selected_families),
        "weights": weights,
        "individual_validation": single_model_metrics,
        "hybrid_validation": selected_validation_metrics,
        "hybrid_test": test_metrics,
        "checkpoint": hybrid_checkpoint_path,
    }
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "hybrid_metrics.json")
    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)
    logger.info("Saved hybrid checkpoint to %s", hybrid_checkpoint_path)
    logger.info("Saved hybrid metrics to %s", report_path)
    return report


def load_hybrid_checkpoint(checkpoint_path: str, device: torch.device):
    """Rebuild and load a saved ensemble checkpoint for inference."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if checkpoint.get("model_type") != "probability_ensemble":
        raise ValueError(f"Not a hybrid ensemble checkpoint: {checkpoint_path}")

    families = checkpoint["model_families"]
    models = []
    for family in families:
        model_config = checkpoint["model_configs"][family]
        models.append(build_model(
            family,
            num_classes=checkpoint.get("num_classes", 3),
            pretrained=False,
            model_name=model_config.get("name"),
            model_kwargs=model_config.get("kwargs")
        ))
    ensemble = ProbabilityEnsemble(models, checkpoint["weights"], families)
    ensemble.load_state_dict(checkpoint["state_dict"])
    return ensemble.to(device).eval()
