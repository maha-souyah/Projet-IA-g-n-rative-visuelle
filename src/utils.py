"""Ce fichier permet de regrouper des fonctions communes utilisées par les autres scripts :
lecture de la configuration, choix de l'appareil de calcul, graine aléatoire, mise en forme des images.
"""
import random  # générateur aléatoire de Python

import numpy as np  # calcul numérique (a son propre générateur aléatoire)
import torch  # tenseurs et calcul GPU
import yaml  # lecture des fichiers de configuration YAML


def load_config(path):
    """Lit un fichier de configuration YAML et le renvoie sous forme de dictionnaire."""
    with open(path, encoding="utf-8") as f:  # ouverture du fichier en UTF-8
        return yaml.safe_load(f)  # conversion du YAML en dictionnaire Python


def get_device(name="auto"):
    """« auto » choisit le GPU s'il est disponible (CUDA, puis Apple MPS), sinon le CPU."""
    if name and name != "auto":  # appareil donné explicitement
        return torch.device(name)  # utilisation de cet appareil
    if torch.cuda.is_available():  # carte graphique NVIDIA disponible
        return torch.device("cuda")  # calcul sur GPU CUDA
    if torch.backends.mps.is_available():  # GPU Apple (puces M1/M2…) disponible
        return torch.device("mps")  # calcul sur GPU Apple
    return torch.device("cpu")  # sinon, calcul sur le processeur


def set_seed(seed):
    """Fixe toutes les graines aléatoires pour rendre les expériences reproductibles."""
    random.seed(seed)  # graine du module random
    np.random.seed(seed)  # graine de NumPy
    torch.manual_seed(seed)  # graine de PyTorch (CPU)
    torch.cuda.manual_seed_all(seed)  # graine de PyTorch sur tous les GPU


def synchronize(device):
    """Attend la fin des calculs GPU, pour mesurer des temps justes."""
    device = torch.device(device)  # conversion en objet torch.device
    if device.type == "cuda":  # GPU NVIDIA
        torch.cuda.synchronize(device)  # attente des calculs CUDA en cours
    elif device.type == "mps":  # GPU Apple
        torch.mps.synchronize()  # attente des calculs MPS en cours


def to_unit_range(x):
    """Ramène des images de [-1, 1] vers [0, 1] pour l'affichage ou l'enregistrement."""
    return ((x + 1) / 2).clamp(0, 1)  # changement d'échelle puis bornage à [0, 1]
