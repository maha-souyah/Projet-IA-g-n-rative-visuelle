"""Processus de diffusion gaussien : planning du bruit et bruitage progressif."""
import math

import numpy as np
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

    # ------------------------------------------------------------------ génération (DDPM)
    def predict_x0(self, x_t, t, eps):
        """Image propre estimée à partir du bruit prédit : x0 = (x_t - sqrt(1 - alpha_barre_t) eps) / sqrt(alpha_barre_t)"""
        return self._extract(self.sqrt_recip_ac, t) * x_t - self._extract(self.sqrt_recipm1_ac, t) * eps

    def predict_eps(self, model, x_t, t, y=None, guidance=None):
        """Bruit prédit par le réseau, avec guidance sans classifieur (Ho & Salimans, 2022).

        Échelle w (guidance) :  eps = eps_vide + w * (eps_classe - eps_vide)
        - None ou 1 : modèle conditionnel simple, sans guidance (1 appel au réseau) ;
        - 0         : modèle sans condition, la classe est ignorée (1 appel) ;
        - w > 1     : on s'éloigne de « l'image quelconque » vers « l'image de la classe » (2 appels).
        """
        if y is None or guidance is None or guidance == 1:
            return model(x_t, t, y)
        null = torch.full_like(y, model.num_classes)  # classe « vide » apprise à l'entraînement
        if guidance == 0:
            return model(x_t, t, null)
        both = model(torch.cat([x_t, x_t]), torch.cat([t, t]), torch.cat([y, null]))
        eps_c, eps_u = both.chunk(2)
        return eps_u + guidance * (eps_c - eps_u)

    def nfe(self, steps, y=None, guidance=None):
        """Nombre d'appels au réseau (par image) pour générer avec `steps` pas."""
        calls = 2 if (y is not None and guidance not in (None, 0, 1)) else 1
        return int(steps) * calls

    @torch.no_grad()
    def p_sample(self, model, x_t, t, y=None, generator=None, guidance=None):
        """Un pas de débruitage x_t -> x_{t-1} (Ho et al., 2020, algorithme 2)."""
        eps = self.predict_eps(model, x_t, t, y, guidance)
        x0 = self.predict_x0(x_t, t, eps).clamp(-1, 1)
        mean = self._extract(self.post_coef_x0, t) * x0 + self._extract(self.post_coef_xt, t) * x_t
        noise = torch.randn(x_t.shape, device=self.device, generator=generator)
        nonzero = (t > 0).float().view(-1, 1, 1, 1)  # pas de bruit au dernier pas
        return mean + nonzero * (0.5 * self._extract(self.post_log_var, t)).exp() * noise

    @torch.no_grad()
    def ddpm_sample(self, model, n, y=None, shape=None, seed=None, return_all=False, guidance=None):
        """Échantillonneur DDPM de référence : part du bruit pur et parcourt les T pas (lent)."""
        shape = tuple(shape or self.image_shape or ())
        if not shape:
            raise ValueError("Forme des images inconnue : passer shape=(C, H, W).")
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        if y is not None:
            y = torch.as_tensor(y, device=self.device).long()
        was_training = model.training
        model.eval()
        x = torch.randn((n, *shape), device=self.device, generator=generator)
        steps = [x] if return_all else None
        for i in reversed(range(self.T)):
            t = torch.full((n,), i, device=self.device, dtype=torch.long)
            x = self.p_sample(model, x, t, y, generator, guidance)
            if return_all:
                steps.append(x)
        model.train(was_training)
        x = x.clamp(-1, 1)
        return (x, steps) if return_all else x

    # ------------------------------------------------------------------ génération (DDIM)
    def ddim_timesteps(self, steps, spacing="uniform"):
        """Sous-suite croissante de pas (0 <= t_1 < ... < t_S = T-1) utilisée par DDIM.

        - uniform   : pas régulièrement espacés ;
        - quadratic : pas serrés près de t = 0 (détails fins) et espacés près du bruit (Song et al., 2021).
        """
        T = self.T
        if steps >= T:
            return np.arange(T)
        if spacing == "uniform":
            ts = np.linspace(0, T - 1, steps).round().astype(int)
        elif spacing == "quadratic":
            ts = (np.linspace(0, 1, steps) ** 2 * (T - 1)).round().astype(int)
            for i in range(1, len(ts)):  # la grille quadratique peut répéter des pas au début
                ts[i] = max(ts[i], ts[i - 1] + 1)
        else:
            raise ValueError(f"Espacement inconnu : {spacing} (uniform ou quadratic)")
        if ts[-1] > T - 1:
            raise ValueError("Trop de pas pour cet espacement.")
        return ts

    @torch.no_grad()
    def ddim_sample(self, model, n, y=None, steps=50, eta=0.0, spacing="uniform", guidance=None,
                    shape=None, seed=None, return_all=False):
        """Échantillonneur DDIM (Song et al., 2021).

        eta = 0 : version déterministe (même bruit de départ -> même image) ;
        eta = 1 : version stochastique, équivalente à DDPM lorsque tous les pas sont utilisés.
        Avec return_all=True, renvoie aussi {"xt": [...], "x0": [...]} : l'image bruitée et
        l'estimation de l'image propre à chaque pas (pour le GIF).
        """
        shape = tuple(shape or self.image_shape or ())
        if not shape:
            raise ValueError("Forme des images inconnue : passer shape=(C, H, W).")
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        if y is not None:
            y = torch.as_tensor(y, device=self.device).long()
        was_training = model.training
        model.eval()
        ts = self.ddim_timesteps(steps, spacing)
        x = torch.randn((n, *shape), device=self.device, generator=generator)
        traj = {"xt": [x], "x0": []}
        for k in reversed(range(len(ts))):
            t_cur = int(ts[k])
            t = torch.full((n,), t_cur, device=self.device, dtype=torch.long)
            ac_t = self.alphas_cumprod[t_cur]
            ac_prev = self.alphas_cumprod[int(ts[k - 1])] if k > 0 else torch.ones((), device=self.device)
            eps = self.predict_eps(model, x, t, y, guidance)
            x0 = self.predict_x0(x, t, eps).clamp(-1, 1)
            eps = (x - ac_t.sqrt() * x0) / (1 - ac_t).sqrt()  # bruit cohérent avec x0 borné
            sigma = eta * ((1 - ac_prev) / (1 - ac_t)).sqrt() * (1 - ac_t / ac_prev).sqrt()
            dir_xt = (1 - ac_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            noise = torch.randn(x.shape, device=self.device, generator=generator) if eta > 0 else 0.0
            x = ac_prev.sqrt() * x0 + dir_xt + sigma * noise
            if return_all:
                traj["xt"].append(x)
                traj["x0"].append(x0)
        model.train(was_training)
        x = x.clamp(-1, 1)
        return (x, traj) if return_all else x

    def sample(self, model, n, y=None, method="ddpm", steps=None, **kw):
        """Point d'entrée commun des échantillonneurs : « ddpm » (T pas) ou « ddim » (steps pas).

        Options : guidance (échelle w), eta et spacing (DDIM), seed, shape, return_all.
        """
        guidance = kw.pop("guidance", None)
        eta = kw.pop("eta", 0.0)
        spacing = kw.pop("spacing", "uniform")
        if method == "ddpm":
            if steps is not None and steps < self.T:
                raise NotImplementedError("Le DDPM parcourt toujours les T pas ; utiliser DDIM pour en faire moins.")
            return self.ddpm_sample(model, n, y=y, guidance=guidance, **kw)
        if method == "ddim":
            return self.ddim_sample(model, n, y=y, steps=steps or 50, eta=eta, spacing=spacing,
                                    guidance=guidance, **kw)
        raise ValueError(f"Échantillonneur inconnu : {method} (ddpm ou ddim)")
