"""Vérification de la mémorisation : le modèle recopie-t-il ses images d'entraînement ?

Pour chaque image générée, on cherche l'image d'entraînement la plus proche (même classe),
dans deux espaces : les pixels et les caractéristiques du classifieur.

Pour savoir si une distance est « trop petite », on la compare à celle d'images réelles
jamais vues (le jeu de test) : un test qui ressemble autant à l'entraînement que nos
images générées est un signe de bonne généralisation, pas de copie.

Indicateurs (par espace) :
- dist_gen / dist_test : distance médiane au plus proche voisin d'entraînement ;
- ratio = dist_gen / dist_test : proche de 1 ou plus -> pas de copie ; très inférieur à 1 -> copie suspecte ;
- part_proches : part des images générées plus proches de l'entraînement que 95 % des images
  de test (on s'attend à environ 5 % si le modèle ne copie pas).

Usage :
    python -m src.memorisation --config configs/fashion_small.yaml \
        --ckpt checkpoints/fashion_small/last.pt --classifier checkpoints/classifier_fashion.pt \
        --method ddim --steps 50 --guidance 2.0
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from src.utils import get_device, load_config, to_unit_range


# --------------------------------------------------------------------------- plus proches voisins
def nearest_neighbors(queries, bank, chunk=512):
    """Pour chaque ligne de `queries` (N, D), distance et indice du plus proche point de `bank` (M, D)."""
    dists, idx = [], []
    for i in range(0, len(queries), chunk):
        d = torch.cdist(queries[i:i + chunk], bank)
        m, j = d.min(dim=1)
        dists.append(m)
        idx.append(j)
    return torch.cat(dists), torch.cat(idx)


def class_wise_neighbors(q_vec, q_lab, b_vec, b_lab):
    """Plus proche voisin cherché parmi les images d'entraînement de la même classe.

    Renvoie (distances, indices dans b_vec) alignés sur q_vec.
    """
    dist = torch.zeros(len(q_vec))
    idx = torch.zeros(len(q_vec), dtype=torch.long)
    for c in q_lab.unique():
        q_pos = (q_lab == c).nonzero().squeeze(1)
        b_pos = (b_lab == c).nonzero().squeeze(1)
        d, j = nearest_neighbors(q_vec[q_pos], b_vec[b_pos])
        dist[q_pos] = d
        idx[q_pos] = b_pos[j]
    return dist, idx


def summarize(space, d_gen, d_test, unit):
    seuil = torch.quantile(d_test, 0.05)  # 5 % des images de test les plus proches de l'entraînement
    return {
        "espace": space,
        "unite": unit,
        "dist_gen": float(d_gen.median()),
        "dist_test": float(d_test.median()),
        "ratio": float(d_gen.median() / d_test.median()),
        "part_proches": float((d_gen < seuil).float().mean()),
    }


# --------------------------------------------------------------------------- figures
def _show(ax, img):
    img = to_unit_range(img).cpu()
    if img.shape[0] == 1:
        ax.imshow(img[0], cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(img.permute(1, 2, 0))
    ax.axis("off")


def figure_neighbors(gen, train, nn_idx, dist, fig_path, k=10, seed=0):
    """Deux séries : les images générées les plus proches de l'entraînement, puis des images au hasard."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = min(k, len(gen))
    closest = dist.argsort()[:k]
    rnd = torch.randperm(len(gen), generator=torch.Generator().manual_seed(seed))[:k]
    rows = [("générées\n(les plus proches)", gen[closest]), ("plus proche\nvoisin réel", train[nn_idx[closest]]),
            ("générées\n(au hasard)", gen[rnd]), ("plus proche\nvoisin réel", train[nn_idx[rnd]])]
    fig, axes = plt.subplots(len(rows), k, figsize=(1.1 * k + 1.6, 1.15 * len(rows)))
    for r, (name, imgs) in enumerate(rows):
        for c in range(k):
            _show(axes[r, c], imgs[c])
        axes[r, 0].text(-0.15, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle("Mémorisation : images générées et leur plus proche voisin d'entraînement", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(fig_path) or ".", exist_ok=True)
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_hist(d_gen, d_test, fig_path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.linspace(0, max(float(d_gen.max()), float(d_test.max())), 40)
    ax.hist(d_test.numpy(), bins=bins, alpha=0.6, label="images de test (jamais vues)", density=True)
    ax.hist(d_gen.numpy(), bins=bins, alpha=0.6, label="images générées", density=True)
    ax.axvline(float(torch.quantile(d_test, 0.05)), color="gray", ls="--", lw=0.8, label="5 % des plus proches (test)")
    ax.set_xlabel(f"distance au plus proche voisin d'entraînement ({label})")
    ax.set_ylabel("densité")
    ax.set_title("Les images générées sont-elles des copies ?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(fig_path) or ".", exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- principal
def memorisation_report(gen, gen_labels, train, train_labels, test, test_labels, clf, device, fig_dir=None, tag=""):
    """Calcule les indicateurs dans l'espace des pixels et des caractéristiques. Renvoie un DataFrame."""
    from src.classifier import features_and_logits

    px = lambda x: x.flatten(1) / np.sqrt(x[0].numel())  # distance quadratique moyenne par pixel
    f_train, _ = features_and_logits(clf, train, device)
    f_gen, _ = features_and_logits(clf, gen, device)
    f_test, _ = features_and_logits(clf, test, device)

    rows = []
    spaces = {"pixels": (px(gen), px(test), px(train), "écart par pixel, échelle [-1, 1]"),
              "caractéristiques": (f_gen, f_test, f_train, "distance euclidienne")}
    for name, (q_gen, q_test, bank, unit) in spaces.items():
        d_gen, nn_gen = class_wise_neighbors(q_gen, gen_labels, bank, train_labels)
        d_test, _ = class_wise_neighbors(q_test, test_labels, bank, train_labels)
        rows.append(summarize(name, d_gen, d_test, unit))
        if fig_dir and name == "pixels":
            figure_neighbors(gen, train, nn_gen, d_gen, os.path.join(fig_dir, f"memorisation_voisins{tag}.png"))
            figure_hist(d_gen, d_test, os.path.join(fig_dir, f"memorisation_distances{tag}.png"), "pixels")
    return pd.DataFrame(rows)


def run(cfg, ckpt, clf_path, out_dir, device, method="ddim", steps=50, eta=0.0, guidance=None,
        spacing="uniform", n_per_class=None):
    from src.classifier import load_classifier
    from src.data import get_dataset, stack_images
    from src.evaluate import generate_for_eval
    from src.sample import load_model
    from src.train import trained_classes

    dcfg, ecfg = cfg["data"], cfg.get("eval", {})
    classes = trained_classes(cfg)
    n = n_per_class or ecfg.get("n_per_class", 100)
    guidance = ecfg.get("default_guidance", 2.0) if guidance is None else guidance

    model, diffusion, _ = load_model(ckpt, device)
    clf = load_classifier(clf_path, device)

    train_ds = get_dataset(dcfg["dataset"], dcfg.get("root", "data/raw"), train=True, classes=classes,
                           max_images=dcfg.get("max_images"), seed=cfg.get("seed", 0))
    test_ds = get_dataset(dcfg["dataset"], dcfg.get("root", "data/raw"), train=False, classes=classes)
    train, train_labels = stack_images(train_ds)  # tout l'entraînement : c'est là qu'une copie se cacherait
    test, test_labels = stack_images(test_ds, n_per_class=n, classes=classes, seed=1)

    gen, gen_labels, spi = generate_for_eval(model, diffusion, classes, n, ecfg.get("batch_size", 250),
                                             seed=cfg.get("seed", 0), method=method, steps=steps, eta=eta,
                                             guidance=guidance, spacing=spacing)
    print(f"{len(gen)} images générées ({method}, {steps} pas, w={guidance:g}) : {spi * 1000:.1f} ms/image")

    tag = f"_{cfg.get('experiment', 'exp')}_{method}{steps}"
    df = memorisation_report(gen, gen_labels, train, train_labels, test, test_labels, clf, device,
                             fig_dir=os.path.join(out_dir, "figures"), tag=tag)
    df.insert(0, "config", f"{method}-{steps}-w{guidance:g}")
    csv_path = os.path.join(out_dir, f"memorisation{tag}.csv")
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(df.to_string(index=False))
    print(f"Résultats : {csv_path}")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--classifier", required=True)
    p.add_argument("--method", default="ddim", choices=["ddpm", "ddim"])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--guidance", type=float, default=None, help="par défaut : eval.default_guidance de la config")
    p.add_argument("--spacing", default="uniform", choices=["uniform", "quadratic"])
    p.add_argument("--n-per-class", type=int, default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    run(load_config(a.config), a.ckpt, a.classifier, a.out, get_device(a.device), a.method, a.steps, a.eta,
        a.guidance, a.spacing, a.n_per_class)


if __name__ == "__main__":
    main()
