"""Références (baselines) pour situer les métriques du modèle de diffusion.

- « gaussienne par pixel » : pour chaque classe, on tire chaque pixel indépendamment
  selon la moyenne / l'écart-type observés. Borne basse : bonne couleur moyenne,
  aucune structure.
- « réel » : de vraies images d'entraînement. Borne haute : ce qu'un générateur
  parfait obtiendrait.
"""
import torch

from src.data import stack_images


def gaussian_pixel_baseline(train_subset, classes, n_per_class, seed=0, max_ref=2000):
    g = torch.Generator().manual_seed(seed)
    imgs, labels = stack_images(train_subset, n_per_class=max_ref // max(len(classes), 1),
                                classes=classes, seed=seed)
    out, out_labels = [], []
    for c in classes:
        xc = imgs[labels == c]
        mu, sd = xc.mean(0), xc.std(0)
        noise = torch.randn((n_per_class, *mu.shape), generator=g)
        out.append((mu + sd * noise).clamp(-1, 1))
        out_labels.append(torch.full((n_per_class,), c, dtype=torch.long))
    return torch.cat(out), torch.cat(out_labels)


def real_baseline(train_subset, classes, n_per_class, seed=0):
    return stack_images(train_subset, n_per_class=n_per_class, classes=classes, seed=seed + 1)
