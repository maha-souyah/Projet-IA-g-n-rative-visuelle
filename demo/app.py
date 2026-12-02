"""Démo : choisir une classe et un nombre d'étapes, afficher les images et le temps de génération.

    pip install gradio
    python demo/app.py --ckpt checkpoints/fashion_small/last.pt            # http://127.0.0.1:7860
    python demo/app.py --ckpt checkpoints/fashion_small/last.pt --share    # lien public (utile sur Colab)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
from PIL import Image
from torchvision.utils import make_grid

from src.data import get_info
from src.sample import load_model
from src.train import trained_classes
from src.utils import get_device, synchronize, to_unit_range

MODES = {
    "DDIM déterministe (rapide)": dict(method="ddim", eta=0.0),
    "DDIM stochastique": dict(method="ddim", eta=1.0),
    "DDPM (référence, 1000 pas, lent)": dict(method="ddpm", eta=0.0),
}


def generate_images(model, diffusion, class_id, mode, steps, guidance, n_images, seed, zoom=4):
    """Génère n images de la classe demandée. Renvoie (image PIL, secondes, nombre d'appels au réseau)."""
    cfg = MODES[mode]
    y = torch.full((int(n_images),), int(class_id), dtype=torch.long)
    kw = dict(method=cfg["method"], eta=cfg["eta"], guidance=float(guidance), seed=int(seed))
    kw["steps"] = diffusion.T if cfg["method"] == "ddpm" else int(steps)
    synchronize(diffusion.device)
    import time
    t0 = time.perf_counter()
    x = diffusion.sample(model, len(y), y=y, **kw)
    synchronize(diffusion.device)
    seconds = time.perf_counter() - t0
    grid = make_grid(to_unit_range(x.cpu()), nrow=min(4, len(y)), padding=2, pad_value=1.0)
    arr = (grid * 255).round().byte().permute(1, 2, 0).numpy()
    img = Image.fromarray(arr if arr.shape[2] == 3 else arr[:, :, 0])
    img = img.resize((img.width * zoom, img.height * zoom), Image.NEAREST)
    return img, seconds, diffusion.nfe(kw["steps"], y=y, guidance=kw["guidance"])


def build_app(ckpt, device):
    import gradio as gr

    model, diffusion, cfg = load_model(ckpt, device)
    names = get_info(cfg["data"]["dataset"]).class_names
    choices = [(names[c], c) for c in trained_classes(cfg)]
    generate_images(model, diffusion, choices[0][1], "DDIM déterministe (rapide)", 2, 1.0, 1, 0)  # préchauffage

    def run(class_id, mode, steps, guidance, n_images, seed):
        img, sec, nfe = generate_images(model, diffusion, class_id, mode, steps, guidance, n_images, seed)
        n = int(n_images)
        info = (f"**{n} image(s) en {sec:.2f} s** ({sec / n * 1000:.0f} ms par image) — "
                f"{nfe} appels au réseau par image — appareil : {diffusion.device}")
        return img, info

    with gr.Blocks(title="Démo : modèle de diffusion") as app:
        gr.Markdown("# Génération d'images par diffusion\nChoisis une classe, une méthode et un nombre d'étapes.")
        with gr.Row():
            with gr.Column():
                cls = gr.Dropdown(choices, value=choices[0][1], label="Classe")
                mode = gr.Radio(list(MODES), value="DDIM déterministe (rapide)", label="Méthode")
                steps = gr.Slider(5, 200, value=20, step=1, label="Nombre d'étapes (DDIM)")
                guidance = gr.Slider(0, 6, value=2, step=0.5,
                                     label="Échelle de guidance (1 = sans guidance, plus haut = classe mieux respectée)")
                n_images = gr.Slider(1, 8, value=4, step=1, label="Nombre d'images")
                seed = gr.Number(value=0, precision=0, label="Graine aléatoire")
                btn = gr.Button("Générer", variant="primary")
            with gr.Column():
                out = gr.Image(label="Images générées", type="pil")
                info = gr.Markdown()
        btn.click(run, [cls, mode, steps, guidance, n_images, seed], [out, info])
    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/fashion_small/last.pt")
    p.add_argument("--device", default="auto")
    p.add_argument("--share", action="store_true", help="crée un lien public (Colab)")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    build_app(a.ckpt, get_device(a.device)).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
