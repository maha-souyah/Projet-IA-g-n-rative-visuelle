"""Entraînement du modèle de diffusion : perte, optimiseur, EMA des poids et limite de temps.

    python -m src.train --config configs/fashion_small.yaml
"""
import copy

import torch
import torch.nn.functional as F

from src.data import get_info
from src.diffusion import GaussianDiffusion
from src.unet import UNet


def trained_classes(cfg):
    """Classes vues à l'entraînement : celles de la config, sinon toutes."""
    classes = cfg["data"].get("classes")
    if classes:
        return list(classes)
    return list(range(get_info(cfg["data"]["dataset"]).num_classes))


def build_model(cfg):
    info = get_info(cfg["data"]["dataset"])
    m = cfg.get("model", {})
    return UNet(
        in_channels=info.channels,
        num_classes=info.num_classes,
        base_ch=m.get("base_ch", 64),
        ch_mults=tuple(m.get("ch_mults", (1, 2, 2))),
        num_res_blocks=m.get("num_res_blocks", 2),
        attn_levels=tuple(m.get("attn_levels", (2,))),
        dropout=m.get("dropout", 0.1),
    )


def build_diffusion(cfg, device):
    d = cfg.get("diffusion", {})
    return GaussianDiffusion(d.get("timesteps", 1000), d.get("schedule", "cosine"), device)


def diffusion_loss(model, diffusion, x0, y, p_uncond=0.1):
    """Perte simplifiée de Ho et al. (2020) : erreur quadratique entre le bruit ajouté et le bruit prédit.

    Avec la probabilité p_uncond, l'étiquette est remplacée par la classe « vide » :
    le même réseau apprend alors aussi le modèle sans condition, utile pour la guidance.
    """
    t = torch.randint(0, diffusion.T, (x0.shape[0],), device=x0.device)
    noise = torch.randn_like(x0)
    x_t = diffusion.q_sample(x0, t, noise)
    if p_uncond > 0:
        drop = torch.rand(y.shape, device=y.device) < p_uncond
        y = torch.where(drop, torch.full_like(y, model.num_classes), y)
    return F.mse_loss(model(x_t, t, y), noise)


class EMA:
    """Moyenne exponentielle des poids : une copie lissée du modèle, utilisée pour générer."""

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p, 1 - self.decay)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)
