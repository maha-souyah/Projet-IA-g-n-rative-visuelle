"""Fonctions communes : configuration, appareil de calcul, graine aléatoire, images."""
import random

import numpy as np
import torch
import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_device(name="auto"):
    """« auto » choisit le GPU s'il est disponible (CUDA, puis Apple MPS), sinon le CPU."""
    if name and name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def synchronize(device):
    """Attend la fin des calculs GPU, pour mesurer des temps justes."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def to_unit_range(x):
    """Ramène des images de [-1, 1] vers [0, 1] pour l'affichage ou l'enregistrement."""
    return ((x + 1) / 2).clamp(0, 1)
