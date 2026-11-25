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


class GaussianDiffusion:
    def __init__(self, timesteps=1000, schedule="cosine", device="cpu"):
        self.T = timesteps
        self.device = torch.device(device)
        betas = make_beta_schedule(schedule, timesteps)
        alphas = 1 - betas
        ac = torch.cumprod(alphas, dim=0)  # alpha_barre_t

        def f32(x):
            return x.float().to(self.device)

        self.betas = f32(betas)
        self.alphas_cumprod = f32(ac)
        self.sqrt_ac = f32(ac.sqrt())
        self.sqrt_1m_ac = f32((1 - ac).sqrt())

    @staticmethod
    def _extract(a, t):
        """Coefficient du pas t de chaque image, mis en forme (B, 1, 1, 1)."""
        return a[t].view(-1, 1, 1, 1)

    def q_sample(self, x0, t, noise=None):
        """Bruitage direct : x_t = sqrt(alpha_barre_t) x0 + sqrt(1 - alpha_barre_t) eps"""
        if noise is None:
            noise = torch.randn_like(x0)
        return self._extract(self.sqrt_ac, t) * x0 + self._extract(self.sqrt_1m_ac, t) * noise
