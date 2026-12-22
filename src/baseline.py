"""Ce fichier permet de produire des références (baselines) pour situer les métriques du modèle de diffusion.

- « gaussienne par pixel » : pour chaque classe, on tire chaque pixel indépendamment
  selon la moyenne / l'écart-type observés. Borne basse : bonne couleur moyenne,
  aucune structure.
- « réel » : de vraies images d'entraînement. Borne haute : ce qu'un générateur
  parfait obtiendrait.
"""
import torch  # tenseurs et tirages aléatoires

from src.data import stack_images  # regroupe des images du jeu de données en un seul tenseur


def gaussian_pixel_baseline(train_subset, classes, n_per_class, seed=0, max_ref=2000):
    """Génère des images « gaussienne par pixel » : n_per_class images par classe, avec leurs étiquettes."""
    g = torch.Generator().manual_seed(seed)  # générateur aléatoire reproductible
    # Images de référence (max_ref au total, réparties entre les classes) servant à estimer les statistiques.
    imgs, labels = stack_images(train_subset, n_per_class=max_ref // max(len(classes), 1),
                                classes=classes, seed=seed)
    out, out_labels = [], []  # listes des images générées et de leurs étiquettes
    for c in classes:  # traitement classe par classe
        xc = imgs[labels == c]  # images de référence de la classe c
        mu, sd = xc.mean(0), xc.std(0)  # moyenne et écart-type de chaque pixel
        noise = torch.randn((n_per_class, *mu.shape), generator=g)  # bruit gaussien standard
        out.append((mu + sd * noise).clamp(-1, 1))  # tirage pixel par pixel, borné à [-1, 1]
        out_labels.append(torch.full((n_per_class,), c, dtype=torch.long))  # étiquettes de la classe c
    return torch.cat(out), torch.cat(out_labels)  # toutes les images et étiquettes réunies


def real_baseline(train_subset, classes, n_per_class, seed=0):
    """Renvoie de vraies images d'entraînement (n_per_class par classe) et leurs étiquettes."""
    # Graine décalée (seed + 1) : images différentes de celles utilisées pour la baseline gaussienne.
    return stack_images(train_subset, n_per_class=n_per_class, classes=classes, seed=seed + 1)
