"""Chargement des jeux de données (Fashion-MNIST, CIFAR-10) avec sous-échantillonnage."""
from dataclasses import dataclass, field

import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

FASHION_MNIST_CLASSES = [
    "T-shirt/haut", "Pantalon", "Pull", "Robe", "Manteau",
    "Sandale", "Chemise", "Basket", "Sac", "Bottine",
]
CIFAR10_CLASSES = [
    "avion", "automobile", "oiseau", "chat", "cerf",
    "chien", "grenouille", "cheval", "bateau", "camion",
]


@dataclass
class DatasetInfo:
    channels: int
    image_size: int
    num_classes: int
    class_names: list = field(default_factory=list)


DATASETS = {
    "fashion_mnist": DatasetInfo(1, 28, 10, FASHION_MNIST_CLASSES),
    "cifar10": DatasetInfo(3, 32, 10, CIFAR10_CLASSES),
}


def get_info(name):
    if name not in DATASETS:
        raise ValueError(f"Jeu inconnu : {name}. Choix : {list(DATASETS)}")
    return DATASETS[name]


def _raw_dataset(name, root, train, augment=False, download=True):
    info = get_info(name)
    tfs = []
    if augment and name == "cifar10":
        tfs.append(transforms.RandomHorizontalFlip())
    tfs += [
        transforms.ToTensor(),  # [0, 1]
        transforms.Normalize([0.5] * info.channels, [0.5] * info.channels),  # -> [-1, 1]
    ]
    cls = datasets.FashionMNIST if name == "fashion_mnist" else datasets.CIFAR10
    return cls(root=root, train=train, download=download, transform=transforms.Compose(tfs))


def get_dataset(name, root="data/raw", train=True, classes=None, max_images=None,
                seed=0, augment=False, download=True):
    """Renvoie un Subset limité à certaines classes et à un nombre maximal d'images.

    Les étiquettes d'origine (0-9) sont conservées : le modèle a toujours 10 classes,
    mais on ne lui demande de générer que les classes vues à l'entraînement.
    """
    ds = _raw_dataset(name, root, train, augment=augment, download=download)
    targets = torch.as_tensor(ds.targets)
    idx = torch.arange(len(targets))
    if classes:
        idx = idx[torch.isin(targets, torch.as_tensor(classes))]
    if max_images and max_images < len(idx):
        g = torch.Generator().manual_seed(seed)
        idx = idx[torch.randperm(len(idx), generator=g)[:max_images]]
    return Subset(ds, idx.tolist())


def subset_targets(subset):
    return torch.as_tensor(subset.dataset.targets)[torch.as_tensor(subset.indices)]


def class_counts(subset, num_classes=10):
    return torch.bincount(subset_targets(subset), minlength=num_classes)


def stack_images(subset, n_per_class=None, classes=None, seed=0):
    """Empile des images réelles (option : n par classe) -> (images, labels)."""
    targets = subset_targets(subset)
    positions = torch.arange(len(subset))
    if n_per_class is not None:
        g = torch.Generator().manual_seed(seed)
        classes = classes if classes is not None else targets.unique().tolist()
        chosen = []
        for c in classes:
            pos_c = positions[targets == c]
            pos_c = pos_c[torch.randperm(len(pos_c), generator=g)[:n_per_class]]
            chosen.append(pos_c)
        positions = torch.cat(chosen)
    images = torch.stack([subset[int(i)][0] for i in positions])
    labels = targets[positions]
    return images, labels
