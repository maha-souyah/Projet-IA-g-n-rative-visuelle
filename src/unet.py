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


def _norm(ch):
    return nn.GroupNorm(min(8, ch), ch)


class ResBlock(nn.Module):
    """Bloc résiduel : deux convolutions, le conditionnement est ajouté entre les deux."""

    def __init__(self, in_ch, out_ch, emb_dim, dropout=0.1):
        super().__init__()
        self.norm1 = _norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch)
        self.norm2 = _norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Auto-attention sur les positions de la carte de caractéristiques."""

    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm = _norm(ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        seq = self.norm(x).flatten(2).transpose(1, 2)  # (B, H*W, C)
        out, _ = self.attn(seq, seq, seq, need_weights=False)
        return x + out.transpose(1, 2).reshape(b, c, h, w)
