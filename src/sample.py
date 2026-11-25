"""Chargement d'un modèle entraîné et génération d'images avec l'échantillonneur DDPM.

    python -m src.sample --ckpt checkpoints/fashion_small/last.pt --n-per-class 8
"""
import argparse
import os
import time

import torch

from src.train import build_diffusion, build_model, trained_classes
from src.utils import get_device, synchronize, to_unit_range


def load_model(ckpt_path, device, use_ema=True):
    """Renvoie (modèle, diffusion, config) à partir d'un checkpoint de src.train.

    Par défaut, ce sont les poids EMA qui sont chargés : ils donnent de meilleures images.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["ema" if use_ema else "model"])
    model.eval()
    return model, build_diffusion(cfg, device), cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n-per-class", type=int, default=8)
    p.add_argument("--classes", type=int, nargs="*", help="par défaut, les classes vues à l'entraînement")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/samples/ddpm.png")
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    from torchvision.utils import save_image

    device = get_device(a.device)
    model, diffusion, cfg = load_model(a.ckpt, device)
    classes = a.classes or trained_classes(cfg)
    y = torch.tensor(classes).repeat_interleave(a.n_per_class)

    synchronize(device)
    start = time.perf_counter()
    x = diffusion.sample(model, len(y), y=y, seed=a.seed)
    synchronize(device)
    elapsed = time.perf_counter() - start

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save_image(to_unit_range(x), a.out, nrow=a.n_per_class)  # une ligne par classe
    print(f"{len(y)} images en {elapsed:.1f} s ({elapsed / len(y) * 1000:.0f} ms/image) -> {a.out}")


if __name__ == "__main__":
    main()
