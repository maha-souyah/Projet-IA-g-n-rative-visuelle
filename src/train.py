"""Ce fichier permet d'entraîner le modèle de diffusion (U-Net conditionné par la classe).

Il contient la perte de diffusion, l'optimiseur, la moyenne exponentielle (EMA) des poids,
la limite de temps, la sauvegarde des checkpoints et des grilles d'images à chaque époque.

    python -m src.train --config configs/fashion_small.yaml
"""
import argparse  # lecture des options de la ligne de commande
import copy  # copie profonde du modèle pour l'EMA
import json  # écriture de l'historique d'entraînement
import os  # gestion des chemins et des dossiers
import time  # mesure du temps écoulé

import torch  # bibliothèque de calcul sur tenseurs
import torch.nn.functional as F  # fonctions de perte (MSE)
from torch.utils.data import DataLoader  # découpe du jeu de données en mini-lots

from src.data import get_dataset, get_info  # chargement des images et caractéristiques du jeu
from src.diffusion import GaussianDiffusion  # processus de bruitage / débruitage
from src.unet import UNet, count_parameters  # réseau U-Net et comptage de ses paramètres
from src.utils import get_device, load_config, set_seed, to_unit_range  # outils généraux


def trained_classes(cfg):
    """Classes vues à l'entraînement : celles de la config, sinon toutes."""
    classes = cfg["data"].get("classes")  # liste de classes éventuellement fixée dans la config
    if classes:  # si une liste est donnée
        return list(classes)  # on la renvoie telle quelle
    return list(range(get_info(cfg["data"]["dataset"]).num_classes))  # sinon toutes les classes : 0..9


def build_model(cfg):
    """Construit le U-Net à partir de la section « model » de la config (avec des valeurs par défaut)."""
    info = get_info(cfg["data"]["dataset"])  # caractéristiques du jeu (canaux, nombre de classes)
    m = cfg.get("model", {})  # paramètres du modèle (dictionnaire vide si absent)
    return UNet(
        in_channels=info.channels,  # 1 canal pour Fashion-MNIST, 3 pour CIFAR-10
        num_classes=info.num_classes,  # nombre de classes pour le conditionnement
        base_ch=m.get("base_ch", 64),  # nombre de canaux du premier niveau
        ch_mults=tuple(m.get("ch_mults", (1, 2, 2))),  # multiplicateurs de canaux à chaque niveau
        num_res_blocks=m.get("num_res_blocks", 2),  # blocs résiduels par niveau
        attn_levels=tuple(m.get("attn_levels", (2,))),  # niveaux où l'on ajoute de l'auto-attention
        dropout=m.get("dropout", 0.1),  # taux de dropout (régularisation)
    )


def build_diffusion(cfg, device):
    """Crée le processus de diffusion (nombre d'étapes T, calendrier de bruit) adapté au jeu d'images."""
    d = cfg.get("diffusion", {})  # paramètres de diffusion de la config
    info = get_info(cfg["data"]["dataset"])  # caractéristiques du jeu (forme des images)
    # T étapes (1000 par défaut), calendrier cosinus par défaut, forme (C, H, W) des images générées
    return GaussianDiffusion(d.get("timesteps", 1000), d.get("schedule", "cosine"), device,
                             image_shape=(info.channels, info.image_size, info.image_size))


def diffusion_loss(model, diffusion, x0, y, p_uncond=0.1):
    """Perte simplifiée de Ho et al. (2020) : erreur quadratique entre le bruit ajouté et le bruit prédit.

    Avec la probabilité p_uncond, l'étiquette est remplacée par la classe « vide » :
    le même réseau apprend alors aussi le modèle sans condition, utile pour la guidance.
    """
    t = torch.randint(0, diffusion.T, (x0.shape[0],), device=x0.device)  # une étape t aléatoire par image
    noise = torch.randn_like(x0)  # bruit gaussien de même forme que les images
    x_t = diffusion.q_sample(x0, t, noise)  # image bruitée à l'étape t (bruitage direct en une fois)
    if p_uncond > 0:  # si l'on entraîne aussi le mode sans condition
        drop = torch.rand(y.shape, device=y.device) < p_uncond  # tirage des images dont on retire l'étiquette
        y = torch.where(drop, torch.full_like(y, model.num_classes), y)  # étiquette « vide » = num_classes
    return F.mse_loss(model(x_t, t, y), noise)  # écart quadratique entre bruit prédit et bruit réel


class EMA:
    """Moyenne exponentielle des poids : une copie lissée du modèle, utilisée pour générer.

    Le taux monte progressivement jusqu'à `decay` : min(decay, (1 + n) / (10 + n)) après n mises à jour.
    Sans ce démarrage progressif, un entraînement court (≈ 1 800 pas avec decay = 0,999) laisse
    environ 17 % des poids aléatoires initiaux dans la moyenne, et les images générées sont du bruit.
    """

    def __init__(self, model, decay=0.999):
        """Crée la copie lissée du modèle, figée (pas de gradient) et en mode évaluation."""
        self.decay = decay  # taux de lissage maximal
        self.num_updates = 0  # nombre de mises à jour effectuées
        self.model = copy.deepcopy(model).eval().requires_grad_(False)  # copie indépendante, sans gradient

    @torch.no_grad()  # aucune trace de gradient pendant la mise à jour
    def update(self, model):
        """Rapproche les poids lissés des poids actuels du modèle entraîné."""
        self.num_updates += 1  # une mise à jour de plus
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))  # taux progressif
        for e, p in zip(self.model.parameters(), model.parameters()):  # paramètres EMA et paramètres courants
            e.lerp_(p, 1 - decay)  # e <- decay * e + (1 - decay) * p
        for e, b in zip(self.model.buffers(), model.buffers()):  # tampons (statistiques non entraînées)
            e.copy_(b)  # recopiés directement, sans moyenne


def gpu_memory_mb(device):
    """Pic de mémoire GPU alloué depuis le début de l'entraînement, en Mo."""
    if device.type != "cuda":  # mesure disponible uniquement sur GPU NVIDIA
        return None  # pas de valeur sur CPU ou MPS
    return round(torch.cuda.max_memory_allocated(device) / 2**20, 1)  # octets -> Mo, arrondi à 0,1


def save_checkpoint(path, model, ema, opt, cfg, epoch, step):
    """Enregistre dans un fichier les éléments nécessaires pour reprendre ou réutiliser l'entraînement."""
    torch.save({
        # poids bruts, poids lissés (EMA) et état de l'optimiseur
        "model": model.state_dict(), "ema": ema.model.state_dict(), "optimizer": opt.state_dict(),
        "config": cfg, "epoch": epoch, "step": step,  # config et position dans l'entraînement
    }, path)


@torch.no_grad()  # génération sans calcul de gradient
def save_samples(path, ema_model, diffusion, classes, guidance, n_per_class=8, steps=50, seed=0):
    """Grille d'images générées (une ligne par classe), pour suivre la qualité au fil des époques."""
    from torchvision.utils import save_image  # import local : utile uniquement ici

    y = torch.tensor(classes, device=diffusion.device).repeat_interleave(n_per_class)  # chaque classe n fois
    # Génération rapide par DDIM avec guidance ; graine fixe pour comparer les époques entre elles
    x = diffusion.sample(ema_model, len(y), y=y, method="ddim", steps=steps, guidance=guidance, seed=seed)
    save_image(to_unit_range(x), path, nrow=n_per_class)  # pixels ramenés dans [0, 1], une ligne par classe


def train(cfg, device):
    """Boucle d'entraînement complète ; renvoie le modèle, l'EMA et l'historique des pertes."""
    t_cfg, d_cfg = cfg.get("train", {}), cfg["data"]  # sections « train » et « data » de la config
    seed = cfg.get("seed", 0)  # graine aléatoire
    set_seed(seed)  # rend l'entraînement reproductible

    # Jeu d'entraînement restreint aux classes choisies et à un nombre maximal d'images
    ds = get_dataset(d_cfg["dataset"], d_cfg.get("root", "data/raw"), train=True,
                     classes=trained_classes(cfg), max_images=d_cfg.get("max_images"),
                     seed=seed, augment=d_cfg.get("augment", False))
    # Mini-lots mélangés ; drop_last écarte le dernier lot incomplet ; pin_memory accélère le transfert GPU
    loader = DataLoader(ds, batch_size=t_cfg.get("batch_size", 128), shuffle=True, drop_last=True,
                        num_workers=t_cfg.get("num_workers", 2), pin_memory=device.type == "cuda")

    model = build_model(cfg).to(device)  # U-Net placé sur l'appareil de calcul
    diffusion = build_diffusion(cfg, device)  # processus de diffusion
    ema = EMA(model, t_cfg.get("ema_decay", 0.999))  # copie lissée des poids
    # Optimiseur AdamW (Adam avec décroissance des poids découplée)
    opt = torch.optim.AdamW(model.parameters(), lr=t_cfg.get("lr", 2e-4),
                            weight_decay=t_cfg.get("weight_decay", 0.0))
    p_uncond = t_cfg.get("p_uncond", 0.1)  # proportion d'étiquettes retirées (pour la guidance)
    grad_clip = t_cfg.get("grad_clip", 1.0)  # norme maximale du gradient

    out_dir = os.path.join(t_cfg.get("out_dir", "checkpoints"), cfg.get("experiment", "exp"))  # dossier
    os.makedirs(out_dir, exist_ok=True)  # création du dossier s'il n'existe pas
    max_seconds = t_cfg.get("max_minutes", 60) * 60  # limite de temps convertie en secondes
    epochs = t_cfg.get("epochs", 50)  # nombre maximal d'époques
    sample_every = t_cfg.get("sample_every", 1)  # fréquence d'enregistrement des grilles d'images
    guidance = cfg.get("eval", {}).get("default_guidance", 2.0)  # force de guidance pour les grilles
    classes = trained_classes(cfg)  # classes à afficher dans les grilles
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)  # sous-dossier des grilles d'images
    # Résumé : taille du jeu, nombre de paramètres en millions, appareil utilisé
    print(f"{len(ds)} images, {count_parameters(model) / 1e6:.2f} M paramètres, appareil : {device}")

    if device.type == "cuda":  # sur GPU NVIDIA
        torch.cuda.reset_peak_memory_stats(device)  # remise à zéro du pic de mémoire mesuré
    history, step, start, out_of_time = [], 0, time.time(), False  # historique, compteur de pas, chrono
    for epoch in range(1, epochs + 1):  # boucle sur les époques (passages complets sur le jeu)
        model.train()  # mode entraînement : dropout actif
        total, n = torch.zeros((), device=device), 0  # somme des pertes et nombre de lots de l'époque
        for x0, y in loader:  # boucle sur les mini-lots (images, étiquettes)
            x0, y = x0.to(device, non_blocking=True), y.to(device, non_blocking=True)  # envoi sur l'appareil
            loss = diffusion_loss(model, diffusion, x0, y, p_uncond)  # calcul de la perte
            opt.zero_grad(set_to_none=True)  # remise à zéro des gradients du pas précédent
            loss.backward()  # rétropropagation : calcul des gradients
            if grad_clip:  # si l'écrêtage est activé
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)  # limite la norme du gradient
            opt.step()  # mise à jour des poids
            ema.update(model)  # mise à jour de la copie lissée
            total += loss.detach()  # cumul de la perte (sans garder le graphe de calcul)
            n += 1  # un lot de plus dans l'époque
            step += 1  # un pas d'optimisation de plus au total
            if time.time() - start > max_seconds:  # limite de temps dépassée
                out_of_time = True  # mémorise l'arrêt pour temps écoulé
                break  # sortie de la boucle des lots

        # Bilan de l'époque : perte moyenne, temps écoulé en minutes, pic de mémoire GPU
        entry = {"epoch": epoch, "step": step, "loss": round(total.item() / max(n, 1), 5),
                 "minutes": round((time.time() - start) / 60, 2), "gpu_mem_mb": gpu_memory_mb(device)}
        history.append(entry)  # ajout à l'historique
        # Affichage du bilan ; la mémoire GPU n'est affichée que si elle est disponible
        print(f"époque {epoch:3d} | perte {entry['loss']:.4f} | {entry['minutes']:.1f} min"
              + (f" | GPU {entry['gpu_mem_mb']} Mo" if entry["gpu_mem_mb"] is not None else ""))
        save_checkpoint(os.path.join(out_dir, "last.pt"), model, ema, opt, cfg, epoch, step)  # sauvegarde
        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:  # fichier d'historique
            json.dump(history, f, indent=1)  # écriture de l'historique au format JSON
        # Grille d'images à la fréquence choisie, ainsi qu'à la dernière époque ou à l'arrêt pour temps
        if sample_every and (epoch % sample_every == 0 or out_of_time or epoch == epochs):
            save_samples(os.path.join(out_dir, "samples", f"epoch_{epoch:03d}.png"), ema.model, diffusion,
                         classes, guidance, seed=seed)
        if out_of_time:  # limite de temps atteinte
            print(f"Limite de temps atteinte ({t_cfg.get('max_minutes', 60)} min) : arrêt.")  # message d'arrêt
            break  # fin de l'entraînement
    return model, ema, history  # modèle entraîné, copie lissée et historique


def main():
    """Lit les options de la ligne de commande, charge la config et lance l'entraînement."""
    p = argparse.ArgumentParser()  # analyseur des arguments
    p.add_argument("--config", required=True)  # chemin du fichier de configuration YAML (obligatoire)
    p.add_argument("--device", default="auto")  # appareil de calcul (auto, cpu, cuda, mps)
    p.add_argument("--max-minutes", type=float, help="remplace train.max_minutes de la config")  # durée max
    a = p.parse_args()  # lecture effective des arguments
    cfg = load_config(a.config)  # chargement de la configuration
    if a.max_minutes is not None:  # si une durée est donnée en ligne de commande
        cfg.setdefault("train", {})["max_minutes"] = a.max_minutes  # elle remplace celle de la config
    train(cfg, get_device(a.device))  # lancement de l'entraînement


if __name__ == "__main__":  # exécuté seulement quand le fichier est lancé directement
    main()  # point d'entrée du script
