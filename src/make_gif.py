"""GIF montrant des images se former étape par étape (DDIM).

Chaque image du GIF contient deux lignes, une colonne par classe :
- en haut, l'image bruitée x_t à cet instant (on part du bruit pur) ;
- en bas, l'estimation de l'image propre x_0 faite par le modèle à cet instant.

Usage :
    python -m src.make_gif --ckpt checkpoints/fashion_small/last.pt --steps 50 --out results/generation.gif
"""
import argparse
import os

import torch
from PIL import Image
from torchvision.utils import make_grid

from src.sample import load_model
from src.train import trained_classes
from src.utils import get_device, to_unit_range


def _frame(xt, x0, scale):
    """Une image du GIF : ligne du haut = x_t, ligne du bas = x_0 estimée."""
    k = len(xt)
    grid = make_grid(to_unit_range(torch.cat([xt, x0]).cpu()), nrow=k, padding=2, pad_value=1.0)
    arr = (grid * 255).round().byte().permute(1, 2, 0).numpy()
    img = Image.fromarray(arr if arr.shape[2] == 3 else arr[:, :, 0])
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST).convert("P", palette=Image.ADAPTIVE)


def make_gif(model, diffusion, classes, out_path, steps=50, eta=0.0, spacing="uniform", guidance=2.0,
             seed=0, scale=6, max_frames=60, ms_per_frame=120, hold_last_ms=2000):
    """Génère une image par classe avec DDIM et enregistre le GIF. Renvoie la liste des images (PIL)."""
    y = torch.as_tensor(classes).long()
    x, traj = diffusion.ddim_sample(model, len(y), y=y, steps=steps, eta=eta, spacing=spacing,
                                    guidance=guidance, seed=seed, return_all=True)
    xts = traj["xt"][:-1] + [x]          # steps + 1 états : du bruit à l'image finale
    x0s = traj["x0"] + [x]               # estimations de x_0 ; la dernière est l'image finale
    keep = torch.linspace(0, len(xts) - 1, min(max_frames, len(xts))).round().long().unique().tolist()
    frames = [_frame(xts[i], x0s[i], scale) for i in keep]
    durations = [ms_per_frame] * len(frames)
    durations[-1] = hold_last_ms  # on laisse l'image finale à l'écran
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    return frames


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--classes", type=int, nargs="*", help="par défaut : les classes vues à l'entraînement")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--spacing", default="uniform", choices=["uniform", "quadratic"])
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/generation.gif")
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    device = get_device(a.device)
    model, diffusion, cfg = load_model(a.ckpt, device)
    classes = a.classes or trained_classes(cfg)
    frames = make_gif(model, diffusion, classes, a.out, a.steps, a.eta, a.spacing, a.guidance, a.seed)
    print(f"GIF de {len(frames)} images -> {a.out}")


if __name__ == "__main__":
    main()
