"""Loss helpers. Currently a thin wrapper; extended in Stage 2 for multi-head losses."""

import torch
import torch.nn as nn


def get_loss_fn(class_weights: torch.Tensor = None) -> nn.Module:
    """Return a CrossEntropyLoss, optionally with class weights for imbalanced data."""
    return nn.CrossEntropyLoss(weight=class_weights)
