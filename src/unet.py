"""U-Net compact qui prédit le bruit, conditionné par le pas de temps et par la classe."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Encodage sinusoïdal du pas de temps t (Vaswani et al., 2017), forme (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ConditionEmbedding(nn.Module):
    """Combine le pas de temps et la classe en un seul vecteur de conditionnement.

    L'indice num_classes est réservé à la classe « vide » : pendant l'entraînement,
    une partie des étiquettes y est remplacée, ce qui permet la guidance sans classifieur.
    """

    def __init__(self, base_ch, emb_dim, num_classes):
        super().__init__()
        self.base_ch = base_ch
        self.null_class = num_classes
        self.time_mlp = nn.Sequential(
            nn.Linear(base_ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim),
        )
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)

    def forward(self, t, y=None):
        emb = self.time_mlp(timestep_embedding(t, self.base_ch))
        if y is None:
            y = torch.full_like(t, self.null_class)
        return emb + self.class_emb(y)
