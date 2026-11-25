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
    def __init__(self, timesteps=1000, schedule="cosine", device="cpu", image_shape=None):
        self.T = timesteps
        self.device = torch.device(device)
        self.image_shape = tuple(image_shape) if image_shape else None  # (C, H, W) des images générées
        betas = make_beta_schedule(schedule, timesteps)
        alphas = 1 - betas
        ac = torch.cumprod(alphas, dim=0)  # alpha_barre_t

        def f32(x):
            return x.float().to(self.device)

        self.betas = f32(betas)
        self.alphas_cumprod = f32(ac)
        self.sqrt_ac = f32(ac.sqrt())
        self.sqrt_1m_ac = f32((1 - ac).sqrt())

        # Loi a posteriori q(x_{t-1} | x_t, x0), utilisée pour retirer le bruit pas à pas.
        ac_prev = torch.cat([torch.ones(1, dtype=ac.dtype), ac[:-1]])
        post_var = betas * (1 - ac_prev) / (1 - ac)
        self.sqrt_recip_ac = f32((1 / ac).sqrt())
        self.sqrt_recipm1_ac = f32((1 / ac - 1).sqrt())
        self.post_coef_x0 = f32(betas * ac_prev.sqrt() / (1 - ac))
        self.post_coef_xt = f32((1 - ac_prev) * alphas.sqrt() / (1 - ac))
        # La variance vaut 0 au premier pas : on la borne pour garder un logarithme fini.
        self.post_log_var = f32(torch.log(torch.cat([post_var[1:2], post_var[1:]])))

    @staticmethod
    def _extract(a, t):
        """Coefficient du pas t de chaque image, mis en forme (B, 1, 1, 1)."""
        return a[t].view(-1, 1, 1, 1)

    def q_sample(self, x0, t, noise=None):
        """Bruitage direct : x_t = sqrt(alpha_barre_t) x0 + sqrt(1 - alpha_barre_t) eps"""
        if noise is None:
            noise = torch.randn_like(x0)
        return self._extract(self.sqrt_ac, t) * x0 + self._extract(self.sqrt_1m_ac, t) * noise
