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


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """U-Net compact : prédit le bruit eps à partir de (x_t, t, y).

    Avec les réglages par défaut, une image 28x28 passe par les résolutions
    28 -> 14 -> 7 (et 32 -> 16 -> 8 pour CIFAR-10), avec de l'attention à 7x7.
    """

    def __init__(self, in_channels=1, base_ch=64, ch_mults=(1, 2, 2), num_res_blocks=2,
                 attn_levels=(2,), num_classes=10, dropout=0.1):
        super().__init__()
        emb_dim = base_ch * 4
        self.num_classes = num_classes
        self.cond = ConditionEmbedding(base_ch, emb_dim, num_classes)
        self.conv_in = nn.Conv2d(in_channels, base_ch, 3, padding=1)

        # Chemin descendant : on garde la taille de chaque sortie pour les connexions de saut.
        self.down = nn.ModuleList()
        skips = [base_ch]
        ch = base_ch
        for level, mult in enumerate(ch_mults):
            out = base_ch * mult
            for _ in range(num_res_blocks):
                self.down.append(ResBlock(ch, out, emb_dim, dropout))
                ch = out
                if level in attn_levels:
                    self.down.append(AttentionBlock(ch))
                skips.append(ch)
            if level < len(ch_mults) - 1:
                self.down.append(Downsample(ch))
                skips.append(ch)

        self.mid = nn.ModuleList([
            ResBlock(ch, ch, emb_dim, dropout), AttentionBlock(ch), ResBlock(ch, ch, emb_dim, dropout),
        ])

        # Chemin montant : chaque bloc résiduel reçoit une connexion de saut concaténée.
        self.up = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mults))):
            out = base_ch * mult
            for _ in range(num_res_blocks + 1):
                self.up.append(ResBlock(ch + skips.pop(), out, emb_dim, dropout))
                ch = out
                if level in attn_levels:
                    self.up.append(AttentionBlock(ch))
            if level > 0:
                self.up.append(Upsample(ch))

        self.out = nn.Sequential(_norm(ch), nn.SiLU(), nn.Conv2d(ch, in_channels, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)  # le modèle prédit un bruit nul au départ
        nn.init.zeros_(self.out[-1].bias)

    @staticmethod
    def _run_block(block, h, emb):
        return block(h, emb) if isinstance(block, ResBlock) else block(h)

    def forward(self, x, t, y=None):
        """x : (B, C, H, W) bruitée, t : (B,) pas de temps, y : (B,) classes ou None (classe vide)."""
        emb = self.cond(t, y)
        h = self.conv_in(x)
        hs = [h]
        for block in self.down:
            h = self._run_block(block, h, emb)
            if not isinstance(block, AttentionBlock):
                hs.append(h)
            else:
                hs[-1] = h
        for block in self.mid:
            h = self._run_block(block, h, emb)
        for block in self.up:
            if isinstance(block, ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = self._run_block(block, h, emb)
        return self.out(h)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
