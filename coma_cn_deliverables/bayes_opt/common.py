"""Shared model / reproducibility helpers (no pandas, no scikit-learn)."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .metrics import calibrate_threshold, metrics_at  # noqa: F401  (re-exported)


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_model(p: dict, pretrained: bool = True) -> nn.Module:
    from torchvision.models import ResNet50_Weights, resnet50
    if os.environ.get("BAYES_OPT_NO_PRETRAINED") == "1":   # offline smoke tests only
        pretrained = False
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    m.fc = nn.Sequential(nn.Dropout(p["dropout"]), nn.Linear(m.fc.in_features, 2))
    frozen = {"none": [], "stem": ["conv1", "bn1"], "layer1": ["conv1", "bn1", "layer1"],
              "layer2": ["conv1", "bn1", "layer1", "layer2"]}[p["freeze"]]
    for name, prm in m.named_parameters():
        if name.split(".")[0] in frozen:
            prm.requires_grad = False
    return m


def save_json(obj, path: Path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
