"""Ce fichier permet de définir le processus de diffusion gaussien : le planning du bruit (beta_t),
le bruitage progressif des images (processus direct) et leur génération par débruitage
(échantillonneurs DDPM et DDIM, avec guidance sans classifieur).
"""
import math  # fonctions mathématiques de base (pi, cos…)

import numpy as np  # calcul numérique sur des tableaux (grilles de pas pour DDIM)
import torch  # tenseurs et calcul sur GPU/CPU


def make_beta_schedule(kind, timesteps):
    """Variances beta_t du bruit ajouté à chaque pas, pour t = 1..T."""
    if kind == "linear":  # planning linéaire de Ho et al. (2020)
        return torch.linspace(1e-4, 0.02, timesteps, dtype=torch.float64)  # beta croît de 1e-4 à 0,02
    if kind == "cosine":  # planning cosinus de Nichol & Dhariwal (2021)
        s = 0.008  # petit décalage qui évite un bruit trop faible au tout début
        x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)  # pas 0..T
        ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi / 2) ** 2  # ᾱ_t suit une courbe en cosinus²
        ac = ac / ac[0]  # normalisation pour avoir ᾱ_0 = 1 (image intacte au départ)
        betas = 1 - ac[1:] / ac[:-1]  # beta_t = 1 - ᾱ_t / ᾱ_{t-1}
        return betas.clamp(0, 0.999)  # borne supérieure pour éviter un beta égal à 1 en fin de chaîne
    raise ValueError(f"Planning inconnu : {kind}")  # nom de planning non reconnu


class GaussianDiffusion:
    """Regroupe les coefficients de la diffusion et les méthodes de bruitage et de génération."""

    def __init__(self, timesteps=1000, schedule="cosine", device="cpu", image_shape=None):
        """Précalcule tous les coefficients dépendant de t (une seule fois, à la création)."""
        self.T = timesteps  # nombre total de pas de diffusion T
        self.device = torch.device(device)  # appareil de calcul (cpu ou cuda)
        self.image_shape = tuple(image_shape) if image_shape else None  # (C, H, W) des images générées
        betas = make_beta_schedule(schedule, timesteps)  # variances du bruit à chaque pas
        alphas = 1 - betas  # alpha_t : part du signal conservée à un pas
        ac = torch.cumprod(alphas, dim=0)  # ᾱ_t : part d'image qui reste après t pas (produit cumulé)

        def f32(x):
            """Convertit en float32 et place le tenseur sur l'appareil de calcul."""
            return x.float().to(self.device)

        self.betas = f32(betas)  # beta_t en float32
        self.alphas_cumprod = f32(ac)  # ᾱ_t en float32
        self.sqrt_ac = f32(ac.sqrt())  # sqrt(ᾱ_t) : poids de l'image propre dans x_t
        self.sqrt_1m_ac = f32((1 - ac).sqrt())  # sqrt(1 - ᾱ_t) : poids du bruit dans x_t

        # Loi a posteriori q(x_{t-1} | x_t, x0), utilisée pour retirer le bruit pas à pas.
        ac_prev = torch.cat([torch.ones(1, dtype=ac.dtype), ac[:-1]])  # ᾱ_{t-1}, avec ᾱ_{-1} = 1
        post_var = betas * (1 - ac_prev) / (1 - ac)  # variance de la loi a posteriori
        self.sqrt_recip_ac = f32((1 / ac).sqrt())  # 1 / sqrt(ᾱ_t), pour retrouver x0
        self.sqrt_recipm1_ac = f32((1 / ac - 1).sqrt())  # sqrt(1/ᾱ_t - 1), pour retrouver x0
        self.post_coef_x0 = f32(betas * ac_prev.sqrt() / (1 - ac))  # poids de x0 dans la moyenne a posteriori
        self.post_coef_xt = f32((1 - ac_prev) * alphas.sqrt() / (1 - ac))  # poids de x_t dans cette moyenne
        # La variance vaut 0 au premier pas : on la remplace par celle du pas suivant pour garder un log fini.
        self.post_log_var = f32(torch.log(torch.cat([post_var[1:2], post_var[1:]])))

    @staticmethod
    def _extract(a, t):
        """Coefficient du pas t de chaque image, mis en forme (B, 1, 1, 1)."""
        return a[t].view(-1, 1, 1, 1)  # forme compatible avec un lot d'images (diffusion sur C, H, W)

    def q_sample(self, x0, t, noise=None):
        """Bruitage direct : x_t = sqrt(ᾱ_t) x0 + sqrt(1 - ᾱ_t) eps"""
        if noise is None:  # aucun bruit fourni
            noise = torch.randn_like(x0)  # bruit gaussien de même forme que les images
        # Mélange image propre + bruit en une seule étape, quel que soit t.
        return self._extract(self.sqrt_ac, t) * x0 + self._extract(self.sqrt_1m_ac, t) * noise

    # ------------------------------------------------------------------ génération (DDPM)
    def predict_x0(self, x_t, t, eps):
        """Image propre estimée à partir du bruit prédit : x0 = (x_t - sqrt(1 - ᾱ_t) eps) / sqrt(ᾱ_t)"""
        # Formule du bruitage direct inversée pour isoler x0.
        return self._extract(self.sqrt_recip_ac, t) * x_t - self._extract(self.sqrt_recipm1_ac, t) * eps

    def predict_eps(self, model, x_t, t, y=None, guidance=None):
        """Bruit prédit par le réseau, avec guidance sans classifieur (Ho & Salimans, 2022).

        Échelle w (guidance) :  eps = eps_vide + w * (eps_classe - eps_vide)
        - None ou 1 : modèle conditionnel simple, sans guidance (1 appel au réseau) ;
        - 0         : modèle sans condition, la classe est ignorée (1 appel) ;
        - w > 1     : on s'éloigne de « l'image quelconque » vers « l'image de la classe » (2 appels).
        """
        if y is None or guidance is None or guidance == 1:  # cas sans guidance
            return model(x_t, t, y)  # un seul passage dans le réseau
        null = torch.full_like(y, model.num_classes)  # classe « vide » apprise à l'entraînement
        if guidance == 0:  # génération sans condition de classe
            return model(x_t, t, null)  # prédiction avec la classe vide
        # Un seul appel sur un lot doublé : moitié avec la classe, moitié avec la classe vide.
        both = model(torch.cat([x_t, x_t]), torch.cat([t, t]), torch.cat([y, null]))
        eps_c, eps_u = both.chunk(2)  # séparation : bruit conditionnel / bruit sans condition
        return eps_u + guidance * (eps_c - eps_u)  # extrapolation dans la direction de la classe

    def nfe(self, steps, y=None, guidance=None):
        """Nombre d'appels au réseau (par image) pour générer avec `steps` pas."""
        calls = 2 if (y is not None and guidance not in (None, 0, 1)) else 1  # 2 appels avec guidance w > 1
        return int(steps) * calls  # total = nombre de pas × appels par pas

    @torch.no_grad()  # pas de calcul de gradient pendant la génération
    def p_sample(self, model, x_t, t, y=None, generator=None, guidance=None):
        """Un pas de débruitage x_t -> x_{t-1} (Ho et al., 2020, algorithme 2)."""
        eps = self.predict_eps(model, x_t, t, y, guidance)  # bruit estimé par le réseau
        x0 = self.predict_x0(x_t, t, eps).clamp(-1, 1)  # image propre estimée, bornée à [-1, 1]
        # Moyenne de la loi a posteriori : combinaison de x0 estimé et de x_t.
        mean = self._extract(self.post_coef_x0, t) * x0 + self._extract(self.post_coef_xt, t) * x_t
        noise = torch.randn(x_t.shape, device=self.device, generator=generator)  # nouveau bruit aléatoire
        nonzero = (t > 0).float().view(-1, 1, 1, 1)  # pas de bruit au dernier pas (t = 0)
        # x_{t-1} = moyenne + écart-type × bruit (écart-type = exp(log_var / 2)).
        return mean + nonzero * (0.5 * self._extract(self.post_log_var, t)).exp() * noise

    @torch.no_grad()  # génération sans gradient
    def ddpm_sample(self, model, n, y=None, shape=None, seed=None, return_all=False, guidance=None):
        """Échantillonneur DDPM de référence : part du bruit pur et parcourt les T pas (lent)."""
        shape = tuple(shape or self.image_shape or ())  # forme d'une image (C, H, W)
        if not shape:  # forme introuvable
            raise ValueError("Forme des images inconnue : passer shape=(C, H, W).")
        generator = None  # générateur aléatoire par défaut
        if seed is not None:  # graine fournie : résultats reproductibles
            generator = torch.Generator(device=self.device).manual_seed(seed)
        if y is not None:  # classes demandées
            y = torch.as_tensor(y, device=self.device).long()  # conversion en tenseur d'entiers
        was_training = model.training  # mémorise le mode du modèle pour le restaurer à la fin
        model.eval()  # mode évaluation (désactive le dropout)
        x = torch.randn((n, *shape), device=self.device, generator=generator)  # départ : bruit pur x_T
        steps = [x] if return_all else None  # liste des images intermédiaires si demandée
        for i in reversed(range(self.T)):  # parcours des pas de T-1 jusqu'à 0
            t = torch.full((n,), i, device=self.device, dtype=torch.long)  # même pas t pour tout le lot
            x = self.p_sample(model, x, t, y, generator, guidance)  # un pas de débruitage
            if return_all:  # sauvegarde de la trajectoire
                steps.append(x)  # ajout de l'image courante
        model.train(was_training)  # remet le modèle dans son mode d'origine
        x = x.clamp(-1, 1)  # pixels bornés à l'intervalle [-1, 1]
        return (x, steps) if return_all else x  # images finales (et trajectoire éventuelle)

    # ------------------------------------------------------------------ génération (DDIM)
    def ddim_timesteps(self, steps, spacing="uniform"):
        """Sous-suite croissante de pas (0 <= t_1 < ... < t_S = T-1) utilisée par DDIM.

        - uniform   : pas régulièrement espacés ;
        - quadratic : pas serrés près de t = 0 (détails fins) et espacés près du bruit (Song et al., 2021).
        """
        T = self.T  # nombre total de pas
        if steps >= T:  # autant de pas que T (ou plus)
            return np.arange(T)  # tous les pas 0..T-1
        if spacing == "uniform":  # espacement régulier
            ts = np.linspace(0, T - 1, steps).round().astype(int)  # steps valeurs entières entre 0 et T-1
        elif spacing == "quadratic":  # espacement quadratique
            ts = (np.linspace(0, 1, steps) ** 2 * (T - 1)).round().astype(int)  # grille élevée au carré
            for i in range(1, len(ts)):  # la grille quadratique peut répéter des pas au début
                ts[i] = max(ts[i], ts[i - 1] + 1)  # chaque pas strictement supérieur au précédent
        else:  # espacement non reconnu
            raise ValueError(f"Espacement inconnu : {spacing} (uniform ou quadratic)")
        if ts[-1] > T - 1:  # le décalage des doublons a fait dépasser T-1
            raise ValueError("Trop de pas pour cet espacement.")
        return ts  # liste croissante des pas retenus

    @torch.no_grad()  # génération sans gradient
    def ddim_sample(self, model, n, y=None, steps=50, eta=0.0, spacing="uniform", guidance=None,
                    shape=None, seed=None, return_all=False):
        """Échantillonneur DDIM (Song et al., 2021).

        eta = 0 : version déterministe (même bruit de départ -> même image) ;
        eta = 1 : version stochastique, équivalente à DDPM lorsque tous les pas sont utilisés.
        Avec return_all=True, renvoie aussi {"xt": [...], "x0": [...]} : l'image bruitée et
        l'estimation de l'image propre à chaque pas (pour le GIF).
        """
        shape = tuple(shape or self.image_shape or ())  # forme d'une image (C, H, W)
        if not shape:  # forme introuvable
            raise ValueError("Forme des images inconnue : passer shape=(C, H, W).")
        generator = None  # générateur aléatoire par défaut
        if seed is not None:  # graine fournie : résultats reproductibles
            generator = torch.Generator(device=self.device).manual_seed(seed)
        if y is not None:  # classes demandées
            y = torch.as_tensor(y, device=self.device).long()  # conversion en tenseur d'entiers
        was_training = model.training  # mémorise le mode du modèle
        model.eval()  # mode évaluation
        ts = self.ddim_timesteps(steps, spacing)  # sous-suite de pas utilisée
        x = torch.randn((n, *shape), device=self.device, generator=generator)  # départ : bruit pur
        traj = {"xt": [x], "x0": []}  # trajectoire : images bruitées et estimations de x0
        for k in reversed(range(len(ts))):  # parcours des pas retenus, du plus grand au plus petit
            t_cur = int(ts[k])  # pas courant
            t = torch.full((n,), t_cur, device=self.device, dtype=torch.long)  # pas courant pour tout le lot
            ac_t = self.alphas_cumprod[t_cur]  # ᾱ au pas courant
            # ᾱ au pas précédent de la sous-suite (1 après le dernier pas : image propre).
            ac_prev = self.alphas_cumprod[int(ts[k - 1])] if k > 0 else torch.ones((), device=self.device)
            eps = self.predict_eps(model, x, t, y, guidance)  # bruit prédit par le réseau
            x0 = self.predict_x0(x, t, eps).clamp(-1, 1)  # image propre estimée, bornée
            eps = (x - ac_t.sqrt() * x0) / (1 - ac_t).sqrt()  # bruit recalculé, cohérent avec x0 borné
            # Écart-type du bruit ajouté : nul si eta = 0 (DDIM déterministe).
            sigma = eta * ((1 - ac_prev) / (1 - ac_t)).sqrt() * (1 - ac_t / ac_prev).sqrt()
            dir_xt = (1 - ac_prev - sigma ** 2).clamp(min=0).sqrt() * eps  # direction qui pointe vers x_t
            # Bruit aléatoire seulement en mode stochastique.
            noise = torch.randn(x.shape, device=self.device, generator=generator) if eta > 0 else 0.0
            x = ac_prev.sqrt() * x0 + dir_xt + sigma * noise  # nouvelle image au pas précédent
            if return_all:  # sauvegarde de la trajectoire
                traj["xt"].append(x)  # image bruitée courante
                traj["x0"].append(x0)  # estimation de l'image propre
        model.train(was_training)  # remet le modèle dans son mode d'origine
        x = x.clamp(-1, 1)  # pixels bornés à [-1, 1]
        return (x, traj) if return_all else x  # images finales (et trajectoire éventuelle)

    def sample(self, model, n, y=None, method="ddpm", steps=None, **kw):
        """Point d'entrée commun des échantillonneurs : « ddpm » (T pas) ou « ddim » (steps pas).

        Options : guidance (échelle w), eta et spacing (DDIM), seed, shape, return_all.
        """
        guidance = kw.pop("guidance", None)  # échelle de guidance (None par défaut)
        eta = kw.pop("eta", 0.0)  # niveau d'aléa de DDIM (0 = déterministe)
        spacing = kw.pop("spacing", "uniform")  # espacement des pas DDIM
        if method == "ddpm":  # échantillonneur DDPM
            if steps is not None and steps < self.T:  # DDPM ne sait pas sauter de pas
                raise NotImplementedError("Le DDPM parcourt toujours les T pas ; utiliser DDIM pour en faire moins.")
            return self.ddpm_sample(model, n, y=y, guidance=guidance, **kw)  # génération DDPM complète
        if method == "ddim":  # échantillonneur DDIM
            # Génération DDIM avec 50 pas par défaut.
            return self.ddim_sample(model, n, y=y, steps=steps or 50, eta=eta, spacing=spacing,
                                    guidance=guidance, **kw)
        raise ValueError(f"Échantillonneur inconnu : {method} (ddpm ou ddim)")  # méthode non reconnue
