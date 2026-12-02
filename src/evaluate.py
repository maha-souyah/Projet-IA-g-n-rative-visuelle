"""Évaluation : compromis vitesse / qualité / diversité.

Pour chaque échantillonneur (DDPM, DDIM eta=0, DDIM eta=1, nombre d'étapes, espacement)
et chaque échelle de guidance, on mesure :
- temps par image (s) et NFE (nombre d'appels au réseau),
- FID-classifieur : distance de Fréchet entre caractéristiques (classifieur maison)
  d'images générées et d'images réelles de test (plus bas = mieux),
- précision de classe : la classe demandée est-elle reconnue ? (plus haut = mieux),
- diversité : distance moyenne entre paires d'images d'une même classe,
  dans l'espace des caractéristiques (à comparer au réel).

ATTENTION : ce FID n'est pas comparable aux FID publiés (Inception) ; il sert à
comparer nos configurations entre elles.

Usage :
    python -m src.evaluate --config configs/fashion_small.yaml \
        --ckpt checkpoints/fashion_small/last.pt --classifier checkpoints/classifier_fashion.pt
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import linalg
from torchvision.utils import save_image

from src.baseline import gaussian_pixel_baseline, real_baseline
from src.classifier import features_and_logits, load_classifier
from src.data import get_dataset, get_info, stack_images
from src.sample import load_model
from src.train import trained_classes
from src.utils import get_device, load_config, synchronize, to_unit_range


# --------------------------------------------------------------------------- métriques
def _sqrtm(m):
    """Racine carrée matricielle, compatible avec les anciennes et les nouvelles versions de SciPy
    (l'option disp a été supprimée dans les versions récentes)."""
    try:
        out = linalg.sqrtm(m, disp=False)
    except TypeError:
        out = linalg.sqrtm(m)
    return out[0] if isinstance(out, tuple) else out


def frechet_distance(f1, f2):
    f1, f2 = f1.double().numpy(), f2.double().numpy()
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = _sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        eps = np.eye(s1.shape[0]) * 1e-6
        covmean = _sqrtm((s1 + eps) @ (s2 + eps))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def mean_pairwise_distance(f):
    n = len(f)
    if n < 2:
        return float("nan")
    d = torch.cdist(f, f)
    return float(d.sum() / (n * (n - 1)))


def compute_metrics(clf, images, labels, real_feats, device):
    feats, logits = features_and_logits(clf, images, device)
    acc = float((logits.argmax(1) == labels).float().mean())
    div = np.mean([mean_pairwise_distance(feats[labels == c]) for c in labels.unique()])
    return {"fid_clf": frechet_distance(feats, real_feats), "class_acc": acc, "diversity": float(div)}


# --------------------------------------------------------------------------- génération
def generate_for_eval(model, diffusion, classes, n_per_class, batch_size, seed=0, **kw):
    labels = torch.tensor(classes).repeat_interleave(n_per_class)
    out, total = [], 0.0
    for k, i in enumerate(range(0, len(labels), batch_size)):
        y = labels[i:i + batch_size]
        synchronize(diffusion.device)
        t0 = time.perf_counter()
        x = diffusion.sample(model, len(y), y=y, seed=seed + k, **kw)
        synchronize(diffusion.device)
        total += time.perf_counter() - t0
        out.append(x.cpu())
    return torch.cat(out), labels, total / len(labels)


def _label(s):
    """Renvoie (nom de la config, famille de courbes)."""
    if s["method"] == "ddpm" and s.get("steps", 1000) >= 1000:
        return "DDPM-1000", "DDPM"
    eta = 1.0 if s["method"] == "ddpm" else s.get("eta", 0.0)
    sp = "" if s.get("spacing", "uniform") == "uniform" else "-quad"
    family = f"DDIM(eta={eta:g}){sp}"
    return f"DDIM(eta={eta:g})-{s['steps']}{sp}", family


# --------------------------------------------------------------------------- figures
def make_figures(df, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(fig_dir, exist_ok=True)
    samp = df[df.group == "sampler"]
    ref = df[df.group == "baseline"]

    # 1) vitesse vs qualité
    fig, ax = plt.subplots(figsize=(6, 4))
    for fam, d in samp.groupby("family"):
        d = d.sort_values("steps")
        ax.plot(d.sec_per_image * 1000, d.fid_clf, "o-", label=fam)
        for _, r in d.iterrows():
            ax.annotate(str(int(r.steps)), (r.sec_per_image * 1000, r.fid_clf), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    for _, r in ref[ref.config == "réel"].iterrows():  # la référence gaussienne écraserait l'échelle
        ax.axhline(r.fid_clf, ls="--", lw=0.8, color="gray", label="réel (borne haute)")
    ax.set_xscale("log")
    ax.set_xlabel("temps par image (ms, échelle log)")
    ax.set_ylabel("FID-classifieur (↓)")
    ax.set_title("Vitesse vs qualité")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "vitesse_vs_qualite.png"), dpi=150)
    plt.close(fig)

    # 2) étapes vs précision et diversité
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for fam, d in samp.groupby("family"):
        d = d.sort_values("steps")
        axes[0].plot(d.steps, d.class_acc, "o-", label=fam)
        axes[1].plot(d.steps, d.diversity, "o-", label=fam)
    real = ref[ref.config == "réel"]
    if len(real):
        axes[1].axhline(real.diversity.iloc[0], ls="--", color="gray", label="réel")
    for a, t in zip(axes, ["précision de classe (↑)", "diversité"]):
        a.set_xscale("log")
        a.set_xlabel("nombre d'étapes")
        a.set_title(t)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "etapes_precision_diversite.png"), dpi=150)
    plt.close(fig)

    # 3) guidance
    g = df[df.group == "guidance"].sort_values("guidance")
    if len(g):
        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(g.guidance, g.class_acc, "o-", color="tab:blue", label="précision")
        ax1.set_xlabel("échelle de guidance w")
        ax1.set_ylabel("précision de classe", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(g.guidance, g.diversity, "s-", color="tab:orange", label="diversité")
        ax2.plot(g.guidance, g.fid_clf / g.fid_clf.max() * g.diversity.max(), ":", color="gray",
                 label="FID (normalisé)")
        ax2.set_ylabel("diversité", color="tab:orange")
        ax1.set_title("Guidance : respect de la classe vs diversité")
        fig.legend(loc="lower center", ncol=3, fontsize=8)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(os.path.join(fig_dir, "guidance.png"), dpi=150)
        plt.close(fig)


# --------------------------------------------------------------------------- principal
def run(cfg, ckpt, clf_path, out_dir, device):
    ecfg = cfg["eval"]
    dcfg = cfg["data"]
    classes = trained_classes(cfg)
    n = ecfg.get("n_per_class", 100)
    bs = ecfg.get("batch_size", 250)
    w0 = ecfg.get("default_guidance", 2.0)
    exp = cfg.get("experiment", "exp")
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)

    model, diffusion, _ = load_model(ckpt, device)
    clf = load_classifier(clf_path, device)

    test = get_dataset(dcfg["dataset"], dcfg.get("root", "data/raw"), train=False, classes=classes)
    real_imgs, _ = stack_images(test, n_per_class=ecfg.get("n_real_per_class", 400), classes=classes)
    real_feats, _ = features_and_logits(clf, real_imgs, device)

    train_ds = get_dataset(dcfg["dataset"], dcfg.get("root", "data/raw"), train=True, classes=classes,
                           max_images=dcfg.get("max_images"), seed=cfg.get("seed", 0))
    rows = []

    # Références
    for name, (imgs, labels) in {
        "réel": real_baseline(train_ds, classes, n),
        "gaussienne/pixel": gaussian_pixel_baseline(train_ds, classes, n),
    }.items():
        m = compute_metrics(clf, imgs, labels, real_feats, device)
        rows.append({"group": "baseline", "config": name, "family": name, "steps": 0, "guidance": None,
                     "nfe": 0, "sec_per_image": None, **m})
        print(f"[référence] {name:20s} {m}")

    def evaluate_one(s, guidance, group):
        kw = dict(method=s["method"], steps=s.get("steps", 50), eta=s.get("eta", 0.0),
                  guidance=guidance, spacing=s.get("spacing", "uniform"))
        imgs, labels, spi = generate_for_eval(model, diffusion, classes, n, bs, seed=cfg.get("seed", 0), **kw)
        m = compute_metrics(clf, imgs, labels, real_feats, device)
        label, family = _label(s)
        steps = min(s.get("steps", diffusion.T), diffusion.T)
        row = {"group": group, "config": label, "family": family,
               "steps": steps, "guidance": guidance,
               "nfe": diffusion.nfe(steps, y=labels, guidance=guidance), "sec_per_image": spi, **m}
        rows.append(row)
        grid_idx = torch.cat([torch.arange(c * n, c * n + 8) for c in range(len(classes))])
        save_image(to_unit_range(imgs[grid_idx]),
                   os.path.join(out_dir, "samples", f"{group}_{label}_w{guidance:g}.png"), nrow=8)
        print(f"[{group}] {label:22s} w={guidance:<4g} {spi * 1000:8.1f} ms/img  {m}")

    for s in ecfg.get("samplers", []):
        evaluate_one(s, w0, "sampler")
    gs = ecfg.get("guidance_sweep")
    if gs:
        for w in gs["scales"]:
            evaluate_one(gs, w, "guidance")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, f"metrics_{exp}.csv")
    df.to_csv(csv_path, index=False)
    make_figures(df, os.path.join(out_dir, "figures"))
    print(f"Résultats : {csv_path}")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--classifier", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    run(load_config(a.config), a.ckpt, a.classifier, a.out, get_device(a.device))


if __name__ == "__main__":
    main()
