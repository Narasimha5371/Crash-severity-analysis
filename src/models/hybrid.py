"""Probability-level ensemble of independently trained crash-severity models."""

import torch
import torch.nn as nn


class ProbabilityEnsemble(nn.Module):
    """Combine class probabilities from multiple classifiers using soft voting."""

    def __init__(
        self,
        models: list[nn.Module],
        weights: list[float],
        model_families: list[str]
    ):
        super().__init__()
        if not models or len(models) != len(weights) or len(models) != len(model_families):
            raise ValueError("Models, weights, and model_families must have matching nonzero lengths.")
        if any(weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ValueError("Ensemble weights must be non-negative with a positive sum.")

        self.models = nn.ModuleList(models)
        normalized_weights = torch.tensor(weights, dtype=torch.float32)
        self.register_buffer("weights", normalized_weights / normalized_weights.sum())
        self.model_families = tuple(model_families)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        probabilities = torch.stack(
            [torch.softmax(model(inputs), dim=1) for model in self.models],
            dim=0
        )
        combined = torch.sum(
            probabilities * self.weights.view(-1, 1, 1),
            dim=0
        )
        return torch.log(combined.clamp_min(torch.finfo(combined.dtype).tiny))
