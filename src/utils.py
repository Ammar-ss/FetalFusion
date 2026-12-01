"""Seeds, devices, configuration files and run folders."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def save_yaml(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def merge(cfg, overrides):
    """Copy of cfg with {"train.epochs": 5, ...} applied; None values are skipped."""
    out = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        if value is None:
            continue
        node = out
        *parents, last = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = value
    return out


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def run_name(model, variant="full", schedule="4-4-1-1", seed=0):
    name = model
    if variant != "full":
        name += f"_{variant}"
    if schedule != "4-4-1-1":
        name += f"_sched{schedule}"
    return f"{name}_seed{seed}"


def load_checkpoint(model, path, device="cpu"):
    """Load a checkpoint from this repository, or a bare state_dict (also from the legacy notebooks)."""
    from .models.fetalfusion import FETALFusion, remap_legacy_keys

    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if isinstance(model, FETALFusion):
        state = remap_legacy_keys(state)
    model.load_state_dict(state)
    return ckpt
