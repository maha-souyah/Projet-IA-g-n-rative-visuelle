"""Ce fichier permet de créer un GIF animé montrant des images se former étape par étape (DDIM).

Chaque image du GIF contient deux lignes, une colonne par classe :
- en haut, l'image bruitée x_t à cet instant (on part du bruit pur) ;
- en bas, l'estimation de l'image propre x_0 faite par le modèle à cet instant.

Usage :
    python -m src.make_gif --ckpt checkpoints/fashion_small/last.pt --steps 50 --out results/generation.gif
"""
import argparse  # lecture des options de la ligne de commande
import os  # création des dossiers de sortie

import torch  # bibliothèque de calcul sur tenseurs
from PIL import Image  # manipulation d'images et écriture du GIF
from torchvision.utils import make_grid  # assemblage de plusieurs images en une grille

from src.sample import load_model  # chargement d'un modèle entraîné
from src.train import trained_classes  # classes vues à l'entraînement
from src.utils import get_device, to_unit_range  # choix de l'appareil et passage de [-1, 1] à [0, 1]


def _frame(xt, x0, scale):
    """Une image du GIF : ligne du haut = x_t, ligne du bas = x_0 estimée."""
    k = len(xt)  # nombre de colonnes = nombre d'images générées (une par classe)
    # Grille de 2 lignes (x_t puis x_0), séparées par une bordure blanche de 2 pixels
    grid = make_grid(to_unit_range(torch.cat([xt, x0]).cpu()), nrow=k, padding=2, pad_value=1.0)
    # Tenseur (C, H, W) aux valeurs dans [0, 1] -> tableau d'entiers 0-255 de forme (H, W, C)
    arr = (grid * 255).round().byte().permute(1, 2, 0).numpy()
    img = Image.fromarray(arr if arr.shape[2] == 3 else arr[:, :, 0])  # couleur, ou gris si 1 canal
    # Agrandissement sans lissage (pixels nets) puis conversion en palette, format attendu par le GIF
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST).convert("P", palette=Image.ADAPTIVE)


def make_gif(model, diffusion, classes, out_path, steps=50, eta=0.0, spacing="uniform", guidance=2.0,
             seed=0, scale=6, max_frames=60, ms_per_frame=120, hold_last_ms=2000):
    """Génère une image par classe avec DDIM et enregistre le GIF. Renvoie la liste des images (PIL)."""
    y = torch.as_tensor(classes).long()  # étiquettes des classes à générer (entiers)
    # Échantillonnage DDIM en conservant tous les états intermédiaires (return_all=True)
    x, traj = diffusion.ddim_sample(model, len(y), y=y, steps=steps, eta=eta, spacing=spacing,
                                    guidance=guidance, seed=seed, return_all=True)
    xts = traj["xt"][:-1] + [x]          # steps + 1 états : du bruit à l'image finale
    x0s = traj["x0"] + [x]               # estimations de x_0 ; la dernière est l'image finale
    # Indices d'étapes régulièrement espacés pour ne pas dépasser max_frames images dans le GIF
    keep = torch.linspace(0, len(xts) - 1, min(max_frames, len(xts))).round().long().unique().tolist()
    frames = [_frame(xts[i], x0s[i], scale) for i in keep]  # construction de chaque image du GIF
    durations = [ms_per_frame] * len(frames)  # durée d'affichage de chaque image, en millisecondes
    durations[-1] = hold_last_ms  # l'image finale reste plus longtemps à l'écran
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)  # crée le dossier de sortie si besoin
    # Écriture du GIF : première image + les suivantes, loop=0 pour une boucle infinie
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    return frames  # liste des images PIL du GIF


def main():
    """Lit les options, charge le modèle et produit le GIF de génération."""
    p = argparse.ArgumentParser()  # analyseur des arguments de la ligne de commande
    p.add_argument("--ckpt", required=True)  # chemin du checkpoint (obligatoire)
    # Classes à générer ; si absent, on reprend celles vues à l'entraînement
    p.add_argument("--classes", type=int, nargs="*", help="par défaut : les classes vues à l'entraînement")
    p.add_argument("--steps", type=int, default=50)  # nombre d'étapes DDIM
    p.add_argument("--eta", type=float, default=0.0)  # 0 = DDIM déterministe, 1 = proche de DDPM
    p.add_argument("--spacing", default="uniform", choices=["uniform", "quadratic"])  # répartition des étapes
    p.add_argument("--guidance", type=float, default=2.0)  # force de la guidance sans classifieur
    p.add_argument("--seed", type=int, default=0)  # graine aléatoire pour un résultat reproductible
    p.add_argument("--out", default="results/generation.gif")  # fichier GIF de sortie
    p.add_argument("--device", default="auto")  # appareil de calcul (auto, cpu, cuda, mps)
    a = p.parse_args()  # lecture effective des arguments

    device = get_device(a.device)  # choix de l'appareil de calcul
    model, diffusion, cfg = load_model(a.ckpt, device)  # chargement du modèle (poids EMA)
    classes = a.classes or trained_classes(cfg)  # classes demandées, sinon celles de l'entraînement
    # Génération et enregistrement du GIF
    frames = make_gif(model, diffusion, classes, a.out, a.steps, a.eta, a.spacing, a.guidance, a.seed)
    print(f"GIF de {len(frames)} images -> {a.out}")  # bilan : nombre d'images et fichier produit


if __name__ == "__main__":  # exécuté seulement quand le fichier est lancé directement
    main()  # point d'entrée du script
