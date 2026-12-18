"""Entraînement du modèle de diffusion : perte, optimiseur, EMA des poids et limite de temps.

    python -m src.train --config configs/fashion_small.yaml
"""
import argparse
import copy
import json
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data import get_dataset, get_info
from src.diffusion import GaussianDiffusion
from src.unet import UNet, count_parameters
from src.utils import get_device, load_config, set_seed, to_unit_range


def trained_classes(cfg):
    """Classes vues à l'entraînement : celles de la config, sinon toutes."""
    classes = cfg["data"].get("classes")
    if classes:
        return list(classes)
    return list(range(get_info(cfg["data"]["dataset"]).num_classes))


def build_model(cfg):
    info = get_info(cfg["data"]["dataset"])
    m = cfg.get("model", {})
    return UNet(
        in_channels=info.channels,
        num_classes=info.num_classes,
        base_ch=m.get("base_ch", 64),
        ch_mults=tuple(m.get("ch_mults", (1, 2, 2))),
        num_res_blocks=m.get("num_res_blocks", 2),
        attn_levels=tuple(m.get("attn_levels", (2,))),
        dropout=m.get("dropout", 0.1),
    )


def build_diffusion(cfg, device):
    d = cfg.get("diffusion", {})
    info = get_info(cfg["data"]["dataset"])
    return GaussianDiffusion(d.get("timesteps", 1000), d.get("schedule", "cosine"), device,
                             image_shape=(info.channels, info.image_size, info.image_size))


def diffusion_loss(model, diffusion, x0, y, p_uncond=0.1):
    """Perte simplifiée de Ho et al. (2020) : erreur quadratique entre le bruit ajouté et le bruit prédit.

    Avec la probabilité p_uncond, l'étiquette est remplacée par la classe « vide » :
    le même réseau apprend alors aussi le modèle sans condition, utile pour la guidance.
    """
    t = torch.randint(0, diffusion.T, (x0.shape[0],), device=x0.device)
    noise = torch.randn_like(x0)
    x_t = diffusion.q_sample(x0, t, noise)
    if p_uncond > 0:
        drop = torch.rand(y.shape, device=y.device) < p_uncond
        y = torch.where(drop, torch.full_like(y, model.num_classes), y)
    return F.mse_loss(model(x_t, t, y), noise)


class EMA:
    """Moyenne exponentielle des poids : une copie lissée du modèle, utilisée pour générer.

    Le taux monte progressivement jusqu'à `decay` : min(decay, (1 + n) / (10 + n)) après n mises à jour.
    Sans ce démarrage progressif, un entraînement court (≈ 1 800 pas avec decay = 0,999) laisse
    environ 17 % des poids aléatoires initiaux dans la moyenne, et les images générées sont du bruit.
    """

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.num_updates = 0
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p, 1 - decay)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def gpu_memory_mb(device):
    """Pic de mémoire GPU alloué depuis le début de l'entraînement, en Mo."""
    if device.type != "cuda":
        return None
    return round(torch.cuda.max_memory_allocated(device) / 2**20, 1)


def save_checkpoint(path, model, ema, opt, cfg, epoch, step):
    torch.save({
        "model": model.state_dict(), "ema": ema.model.state_dict(), "optimizer": opt.state_dict(),
        "config": cfg, "epoch": epoch, "step": step,
    }, path)


@torch.no_grad()
def save_samples(path, ema_model, diffusion, classes, guidance, n_per_class=8, steps=50, seed=0):
    """Grille d'images générées (une ligne par classe), pour suivre la qualité au fil des époques."""
    from torchvision.utils import save_image

    y = torch.tensor(classes, device=diffusion.device).repeat_interleave(n_per_class)
    x = diffusion.sample(ema_model, len(y), y=y, method="ddim", steps=steps, guidance=guidance, seed=seed)
    save_image(to_unit_range(x), path, nrow=n_per_class)


def train(cfg, device):
    t_cfg, d_cfg = cfg.get("train", {}), cfg["data"]
    seed = cfg.get("seed", 0)
    set_seed(seed)

    ds = get_dataset(d_cfg["dataset"], d_cfg.get("root", "data/raw"), train=True,
                     classes=trained_classes(cfg), max_images=d_cfg.get("max_images"),
                     seed=seed, augment=d_cfg.get("augment", False))
    loader = DataLoader(ds, batch_size=t_cfg.get("batch_size", 128), shuffle=True, drop_last=True,
                        num_workers=t_cfg.get("num_workers", 2), pin_memory=device.type == "cuda")

    model = build_model(cfg).to(device)
    diffusion = build_diffusion(cfg, device)
    ema = EMA(model, t_cfg.get("ema_decay", 0.999))
    opt = torch.optim.AdamW(model.parameters(), lr=t_cfg.get("lr", 2e-4),
                            weight_decay=t_cfg.get("weight_decay", 0.0))
    p_uncond = t_cfg.get("p_uncond", 0.1)
    grad_clip = t_cfg.get("grad_clip", 1.0)

    out_dir = os.path.join(t_cfg.get("out_dir", "checkpoints"), cfg.get("experiment", "exp"))
    os.makedirs(out_dir, exist_ok=True)
    max_seconds = t_cfg.get("max_minutes", 60) * 60
    epochs = t_cfg.get("epochs", 50)
    sample_every = t_cfg.get("sample_every", 1)
    guidance = cfg.get("eval", {}).get("default_guidance", 2.0)
    classes = trained_classes(cfg)
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    print(f"{len(ds)} images, {count_parameters(model) / 1e6:.2f} M paramètres, appareil : {device}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history, step, start, out_of_time = [], 0, time.time(), False
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = torch.zeros((), device=device), 0
        for x0, y in loader:
            x0, y = x0.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = diffusion_loss(model, diffusion, x0, y, p_uncond)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            ema.update(model)
            total += loss.detach()
            n += 1
            step += 1
            if time.time() - start > max_seconds:
                out_of_time = True
                break

        entry = {"epoch": epoch, "step": step, "loss": round(total.item() / max(n, 1), 5),
                 "minutes": round((time.time() - start) / 60, 2), "gpu_mem_mb": gpu_memory_mb(device)}
        history.append(entry)
        print(f"époque {epoch:3d} | perte {entry['loss']:.4f} | {entry['minutes']:.1f} min"
              + (f" | GPU {entry['gpu_mem_mb']} Mo" if entry["gpu_mem_mb"] is not None else ""))
        save_checkpoint(os.path.join(out_dir, "last.pt"), model, ema, opt, cfg, epoch, step)
        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=1)
        if sample_every and (epoch % sample_every == 0 or out_of_time or epoch == epochs):
            save_samples(os.path.join(out_dir, "samples", f"epoch_{epoch:03d}.png"), ema.model, diffusion,
                         classes, guidance, seed=seed)
        if out_of_time:
            print(f"Limite de temps atteinte ({t_cfg.get('max_minutes', 60)} min) : arrêt.")
            break
    return model, ema, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-minutes", type=float, help="remplace train.max_minutes de la config")
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.max_minutes is not None:
        cfg.setdefault("train", {})["max_minutes"] = a.max_minutes
    train(cfg, get_device(a.device))


if __name__ == "__main__":
    main()
