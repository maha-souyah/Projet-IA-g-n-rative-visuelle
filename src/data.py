"""Ce fichier permet de charger les jeux d'images (Fashion-MNIST, CIFAR-10) et d'en garder un sous-ensemble.

Il fournit les informations de chaque jeu (canaux, taille, classes), le chargement normalisé
dans [-1, 1], le filtrage par classes et par nombre d'images, ainsi que de petits outils
pour compter les classes et empiler des images réelles.
"""
from dataclasses import dataclass, field  # outils pour décrire simplement une structure de données

import torch  # bibliothèque de calcul sur tenseurs
from torch.utils.data import Subset  # vue d'un jeu de données limitée à certains indices
from torchvision import datasets, transforms  # jeux d'images prêts à l'emploi et transformations

# Noms lisibles des 10 classes de Fashion-MNIST, dans l'ordre des étiquettes 0 à 9
FASHION_MNIST_CLASSES = [
    "T-shirt/haut", "Pantalon", "Pull", "Robe", "Manteau",  # étiquettes 0 à 4
    "Sandale", "Chemise", "Basket", "Sac", "Bottine",  # étiquettes 5 à 9
]
# Noms lisibles des 10 classes de CIFAR-10, dans l'ordre des étiquettes 0 à 9
CIFAR10_CLASSES = [
    "avion", "automobile", "oiseau", "chat", "cerf",  # étiquettes 0 à 4
    "chien", "grenouille", "cheval", "bateau", "camion",  # étiquettes 5 à 9
]


@dataclass  # génère automatiquement le constructeur à partir des champs
class DatasetInfo:
    """Caractéristiques d'un jeu d'images : canaux, taille, nombre et noms des classes."""

    channels: int  # nombre de canaux (1 = niveaux de gris, 3 = couleur RVB)
    image_size: int  # côté de l'image carrée, en pixels
    num_classes: int  # nombre total de classes du jeu
    class_names: list = field(default_factory=list)  # noms des classes (liste vide par défaut)


# Table des jeux disponibles : nom court -> caractéristiques
DATASETS = {
    "fashion_mnist": DatasetInfo(1, 28, 10, FASHION_MNIST_CLASSES),  # images 28x28 en niveaux de gris
    "cifar10": DatasetInfo(3, 32, 10, CIFAR10_CLASSES),  # images 32x32 en couleur
}


def get_info(name):
    """Renvoie les caractéristiques du jeu demandé, ou lève une erreur si le nom est inconnu."""
    if name not in DATASETS:  # nom absent de la table
        raise ValueError(f"Jeu inconnu : {name}. Choix : {list(DATASETS)}")  # message avec les choix possibles
    return DATASETS[name]  # caractéristiques du jeu


def _raw_dataset(name, root, train, augment=False, download=True):
    """Charge le jeu complet (train ou test) avec les transformations qui ramènent les pixels dans [-1, 1]."""
    info = get_info(name)  # caractéristiques du jeu (nombre de canaux notamment)
    tfs = []  # liste des transformations appliquées à chaque image
    if augment and name == "cifar10":  # augmentation réservée à CIFAR-10
        tfs.append(transforms.RandomHorizontalFlip())  # retournement horizontal aléatoire (effet miroir)
    tfs += [
        transforms.ToTensor(),  # image PIL -> tenseur aux valeurs dans [0, 1]
        transforms.Normalize([0.5] * info.channels, [0.5] * info.channels),  # (x - 0,5) / 0,5 -> [-1, 1]
    ]
    # Classe torchvision correspondant au jeu demandé
    cls = datasets.FashionMNIST if name == "fashion_mnist" else datasets.CIFAR10
    # Téléchargement éventuel et chargement avec la chaîne de transformations
    return cls(root=root, train=train, download=download, transform=transforms.Compose(tfs))


def get_dataset(name, root="data/raw", train=True, classes=None, max_images=None,
                seed=0, augment=False, download=True):
    """Renvoie un Subset limité à certaines classes et à un nombre maximal d'images.

    Les étiquettes d'origine (0-9) sont conservées : le modèle a toujours 10 classes,
    mais on ne lui demande de générer que les classes vues à l'entraînement.
    """
    ds = _raw_dataset(name, root, train, augment=augment, download=download)  # jeu complet
    targets = torch.as_tensor(ds.targets)  # étiquettes de toutes les images sous forme de tenseur
    idx = torch.arange(len(targets))  # indices de toutes les images : 0, 1, 2, ...
    if classes:  # si une liste de classes est fournie
        idx = idx[torch.isin(targets, torch.as_tensor(classes))]  # on garde les images de ces classes
    if max_images and max_images < len(idx):  # si on limite le nombre d'images
        g = torch.Generator().manual_seed(seed)  # générateur aléatoire à graine fixe (tirage reproductible)
        idx = idx[torch.randperm(len(idx), generator=g)[:max_images]]  # tirage aléatoire de max_images indices
    return Subset(ds, idx.tolist())  # vue du jeu restreinte aux indices retenus


def subset_targets(subset):
    """Renvoie les étiquettes des seules images contenues dans le Subset."""
    return torch.as_tensor(subset.dataset.targets)[torch.as_tensor(subset.indices)]  # étiquettes gardées


def class_counts(subset, num_classes=10):
    """Compte le nombre d'images de chaque classe dans le Subset."""
    return torch.bincount(subset_targets(subset), minlength=num_classes)  # un compteur par classe, même vide


def stack_images(subset, n_per_class=None, classes=None, seed=0):
    """Empile des images réelles (option : n par classe) -> (images, labels)."""
    targets = subset_targets(subset)  # étiquettes des images du Subset
    positions = torch.arange(len(subset))  # positions 0..N-1 à l'intérieur du Subset
    if n_per_class is not None:  # sélection d'un nombre fixe d'images par classe
        g = torch.Generator().manual_seed(seed)  # tirage reproductible
        classes = classes if classes is not None else targets.unique().tolist()  # par défaut, classes présentes
        chosen = []  # positions retenues, classe par classe
        for c in classes:  # parcours de chaque classe
            pos_c = positions[targets == c]  # positions des images de la classe c
            pos_c = pos_c[torch.randperm(len(pos_c), generator=g)[:n_per_class]]  # n images tirées au hasard
            chosen.append(pos_c)  # ajout à la sélection
        positions = torch.cat(chosen)  # concaténation de toutes les positions retenues
    images = torch.stack([subset[int(i)][0] for i in positions])  # lecture et empilement en un seul tenseur
    labels = targets[positions]  # étiquettes correspondantes
    return images, labels  # tenseur d'images (N, C, H, W) et tenseur d'étiquettes (N,)
