"""Processus de diffusion gaussien : planning du bruit et bruitage progressif."""
import math

import torch


def make_beta_schedule(kind, timesteps):
    """Variances beta_t du bruit ajouté à chaque pas, pour t = 1..T."""
    if kind == "linear":  # Ho et al. (2020)
        return torch.linspace(1e-4, 0.02, timesteps, dtype=torch.float64)
    if kind == "cosine":  # Nichol & Dhariwal (2021)
        s = 0.008
        x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
        ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = 1 - ac[1:] / ac[:-1]
        return betas.clamp(0, 0.999)
    raise ValueError(f"Planning inconnu : {kind}")
