"""Ce fichier permet de charger un modèle entraîné et de générer des images avec l'échantillonneur DDPM.

Il produit une grille d'images (une ligne par classe) et affiche le temps de génération.

    python -m src.sample --ckpt checkpoints/fashion_small/last.pt --n-per-class 8
"""
import argparse  # lecture des options passées en ligne de commande
import os  # création des dossiers de sortie
import time  # mesure du temps de génération

import torch  # bibliothèque de calcul sur tenseurs

from src.train import build_diffusion, build_model, trained_classes  # mêmes constructeurs qu'à l'entraînement
from src.utils import get_device, synchronize, to_unit_range  # outils : appareil, synchro GPU, mise à l'échelle


def load_model(ckpt_path, device, use_ema=True):
    """Renvoie (modèle, diffusion, config) à partir d'un checkpoint de src.train.

    Par défaut, ce sont les poids EMA qui sont chargés : ils donnent de meilleures images.
    """
    # Lecture du fichier de sauvegarde ; weights_only=False car il contient aussi la config (dictionnaire)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]  # configuration utilisée à l'entraînement
    model = build_model(cfg).to(device)  # même architecture U-Net, placée sur l'appareil
    model.load_state_dict(ckpt["ema" if use_ema else "model"])  # poids lissés (EMA) ou poids bruts
    model.eval()  # mode évaluation : dropout désactivé
    return model, build_diffusion(cfg, device), cfg  # modèle, processus de diffusion et config


def main():
    """Lit les options, génère les images demandées et les enregistre dans une grille PNG."""
    p = argparse.ArgumentParser()  # analyseur des arguments de la ligne de commande
    p.add_argument("--ckpt", required=True)  # chemin du checkpoint (obligatoire)
    p.add_argument("--n-per-class", type=int, default=8)  # nombre d'images par classe
    # Classes à générer ; si absent, on reprend celles vues à l'entraînement
    p.add_argument("--classes", type=int, nargs="*", help="par défaut, les classes vues à l'entraînement")
    p.add_argument("--seed", type=int, default=0)  # graine aléatoire pour un résultat reproductible
    p.add_argument("--out", default="results/samples/ddpm.png")  # fichier image de sortie
    p.add_argument("--device", default="auto")  # appareil de calcul (auto, cpu, cuda, mps)
    a = p.parse_args()  # lecture effective des arguments

    from torchvision.utils import save_image  # import local : utile uniquement pour l'enregistrement

    device = get_device(a.device)  # choix de l'appareil de calcul
    model, diffusion, cfg = load_model(a.ckpt, device)  # chargement du modèle entraîné
    classes = a.classes or trained_classes(cfg)  # classes demandées, sinon celles de l'entraînement
    y = torch.tensor(classes).repeat_interleave(a.n_per_class)  # étiquettes : chaque classe répétée n fois

    synchronize(device)  # attend la fin des calculs GPU en cours pour un chronométrage juste
    start = time.perf_counter()  # début du chronomètre
    x = diffusion.sample(model, len(y), y=y, seed=a.seed)  # génération DDPM (débruitage pas à pas)
    synchronize(device)  # attend que le GPU ait vraiment fini
    elapsed = time.perf_counter() - start  # durée de la génération, en secondes

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)  # crée le dossier de sortie si besoin
    save_image(to_unit_range(x), a.out, nrow=a.n_per_class)  # pixels ramenés dans [0, 1] ; une ligne par classe
    # Bilan : nombre d'images, temps total, temps moyen par image et fichier produit
    print(f"{len(y)} images en {elapsed:.1f} s ({elapsed / len(y) * 1000:.0f} ms/image) -> {a.out}")


if __name__ == "__main__":  # exécuté seulement quand le fichier est lancé directement
    main()  # point d'entrée du script
