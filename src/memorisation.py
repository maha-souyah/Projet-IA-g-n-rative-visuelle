"""Ce fichier permet de vérifier si le modèle de diffusion mémorise, c'est-à-dire s'il recopie
ses images d'entraînement au lieu d'en créer de nouvelles.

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
import argparse  # lecture des arguments de la ligne de commande
import os  # gestion des chemins et des dossiers

import numpy as np  # calcul numérique (racine carrée, intervalles d'histogramme)
import pandas as pd  # tableau de résultats (DataFrame) et export CSV
import torch  # calcul sur tenseurs

from src.utils import get_device, load_config, to_unit_range  # outils : matériel, config, passage en [0, 1]


# --------------------------------------------------------------------------- plus proches voisins
def nearest_neighbors(queries, bank, chunk=512):
    """Pour chaque ligne de `queries` (N, D), distance et indice du plus proche point de `bank` (M, D)."""
    dists, idx = [], []  # listes qui accumulent les résultats de chaque paquet
    for i in range(0, len(queries), chunk):  # traitement par paquets pour limiter la mémoire utilisée
        d = torch.cdist(queries[i:i + chunk], bank)  # matrice des distances euclidiennes paquet x banque
        m, j = d.min(dim=1)  # plus petite distance et indice du voisin pour chaque requête
        dists.append(m)  # mémorise les distances minimales
        idx.append(j)  # mémorise les indices des plus proches voisins
    return torch.cat(dists), torch.cat(idx)  # regroupe tous les paquets


def class_wise_neighbors(q_vec, q_lab, b_vec, b_lab):
    """Plus proche voisin cherché parmi les images d'entraînement de la même classe.

    Renvoie (distances, indices dans b_vec) alignés sur q_vec.
    """
    dist = torch.zeros(len(q_vec))  # distance au plus proche voisin pour chaque requête
    idx = torch.zeros(len(q_vec), dtype=torch.long)  # indice du plus proche voisin pour chaque requête
    for c in q_lab.unique():  # traitement classe par classe
        q_pos = (q_lab == c).nonzero().squeeze(1)  # positions des requêtes de la classe c
        b_pos = (b_lab == c).nonzero().squeeze(1)  # positions des images de la banque de la classe c
        d, j = nearest_neighbors(q_vec[q_pos], b_vec[b_pos])  # recherche limitée à la même classe
        dist[q_pos] = d  # range les distances à la bonne place
        idx[q_pos] = b_pos[j]  # convertit l'indice local à la classe en indice global de la banque
    return dist, idx  # distances et indices alignés sur les requêtes


def summarize(space, d_gen, d_test, unit):
    """Résume les distances d'un espace en indicateurs de mémorisation (médianes, ratio, part proche)."""
    seuil = torch.quantile(d_test, 0.05)  # 5 % des images de test les plus proches de l'entraînement
    return {  # dictionnaire qui deviendra une ligne du tableau de résultats
        "espace": space,  # nom de l'espace (pixels ou caractéristiques)
        "unite": unit,  # unité de la distance
        "dist_gen": float(d_gen.median()),  # distance médiane des images générées
        "dist_test": float(d_test.median()),  # distance médiane des images de test
        "ratio": float(d_gen.median() / d_test.median()),  # comparaison générées / test
        "part_proches": float((d_gen < seuil).float().mean()),  # part de générées sous le seuil des 5 %
    }


# --------------------------------------------------------------------------- figures
def _show(ax, img):
    """Affiche une image (niveaux de gris ou couleur) dans une case de figure, sans axes."""
    img = to_unit_range(img).cpu()  # passage de [-1, 1] à [0, 1] pour l'affichage
    if img.shape[0] == 1:  # un seul canal : image en niveaux de gris
        ax.imshow(img[0], cmap="gray", vmin=0, vmax=1)  # affichage en gris
    else:  # trois canaux : image en couleur
        ax.imshow(img.permute(1, 2, 0))  # réordonne en (hauteur, largeur, canaux) pour matplotlib
    ax.axis("off")  # masque les axes


def figure_neighbors(gen, train, nn_idx, dist, fig_path, k=10, seed=0):
    """Deux séries : les images générées les plus proches de l'entraînement, puis des images au hasard."""
    import matplotlib  # bibliothèque de figures
    matplotlib.use("Agg")  # rendu sans fenêtre, directement dans un fichier
    import matplotlib.pyplot as plt  # interface de tracé

    k = min(k, len(gen))  # pas plus d'exemples que d'images disponibles
    closest = dist.argsort()[:k]  # indices des k images générées les plus proches de l'entraînement
    # k images tirées au hasard, avec une graine fixe pour la reproductibilité
    rnd = torch.randperm(len(gen), generator=torch.Generator().manual_seed(seed))[:k]
    # quatre lignes : générées proches, leurs voisins réels, générées au hasard, leurs voisins réels
    rows = [("générées\n(les plus proches)", gen[closest]), ("plus proche\nvoisin réel", train[nn_idx[closest]]),
            ("générées\n(au hasard)", gen[rnd]), ("plus proche\nvoisin réel", train[nn_idx[rnd]])]
    fig, axes = plt.subplots(len(rows), k, figsize=(1.1 * k + 1.6, 1.15 * len(rows)))  # grille de cases
    for r, (name, imgs) in enumerate(rows):  # pour chaque ligne de la grille
        for c in range(k):  # pour chaque colonne
            _show(axes[r, c], imgs[c])  # affiche l'image correspondante
        # titre de la ligne écrit à gauche de la première case
        axes[r, 0].text(-0.15, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    # titre
    fig.suptitle("Mémorisation : images générées et leur plus proche voisin d'entraînement", fontsize=10)
    fig.tight_layout()  # ajuste les espacements
    os.makedirs(os.path.dirname(fig_path) or ".", exist_ok=True)  # crée le dossier de sortie si besoin
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")  # enregistre la figure
    plt.close(fig)  # libère la mémoire de la figure


def figure_hist(d_gen, d_test, fig_path, label):
    """Trace les histogrammes des distances au plus proche voisin pour les images de test et générées."""
    import matplotlib  # bibliothèque de figures
    matplotlib.use("Agg")  # rendu sans fenêtre
    import matplotlib.pyplot as plt  # interface de tracé

    fig, ax = plt.subplots(figsize=(6, 3.5))  # une seule zone de tracé
    bins = np.linspace(0, max(float(d_gen.max()), float(d_test.max())), 40)  # 40 intervalles communs
    # histogramme des distances des images de test (référence)
    ax.hist(d_test.numpy(), bins=bins, alpha=0.6, label="images de test (jamais vues)", density=True)
    # idem pour les générées
    ax.hist(d_gen.numpy(), bins=bins, alpha=0.6, label="images générées", density=True)
    # ligne verticale au seuil des 5 % d'images de test les plus proches
    ax.axvline(float(torch.quantile(d_test, 0.05)), color="gray", ls="--", lw=0.8, label="5 % des plus proches (test)")
    ax.set_xlabel(f"distance au plus proche voisin d'entraînement ({label})")  # légende de l'axe x
    ax.set_ylabel("densité")  # légende de l'axe y
    ax.set_title("Les images générées sont-elles des copies ?")  # titre
    ax.legend(fontsize=8)  # affiche la légende
    fig.tight_layout()  # ajuste les espacements
    os.makedirs(os.path.dirname(fig_path) or ".", exist_ok=True)  # crée le dossier si besoin
    fig.savefig(fig_path, dpi=150)  # enregistre la figure
    plt.close(fig)  # libère la mémoire


# --------------------------------------------------------------------------- principal
def memorisation_report(gen, gen_labels, train, train_labels, test, test_labels, clf, device, fig_dir=None, tag=""):
    """Calcule les indicateurs dans l'espace des pixels et des caractéristiques. Renvoie un DataFrame."""
    from src.classifier import features_and_logits  # import local : extraction des caractéristiques

    px = lambda x: x.flatten(1) / np.sqrt(x[0].numel())  # distance quadratique moyenne par pixel
    f_train, _ = features_and_logits(clf, train, device)  # caractéristiques des images d'entraînement
    f_gen, _ = features_and_logits(clf, gen, device)  # caractéristiques des images générées
    f_test, _ = features_and_logits(clf, test, device)  # caractéristiques des images de test

    rows = []  # lignes du tableau final
    # pour chaque espace : (requêtes générées, requêtes test, banque d'entraînement, unité)
    spaces = {"pixels": (px(gen), px(test), px(train), "écart par pixel, échelle [-1, 1]"),
              "caractéristiques": (f_gen, f_test, f_train, "distance euclidienne")}
    for name, (q_gen, q_test, bank, unit) in spaces.items():  # boucle sur les deux espaces
        d_gen, nn_gen = class_wise_neighbors(q_gen, gen_labels, bank, train_labels)  # voisins des générées
        d_test, _ = class_wise_neighbors(q_test, test_labels, bank, train_labels)  # voisins des images de test
        rows.append(summarize(name, d_gen, d_test, unit))  # ajoute les indicateurs de cet espace
        if fig_dir and name == "pixels":  # figures produites uniquement pour l'espace des pixels
            figure_neighbors(gen, train, nn_gen, d_gen, os.path.join(fig_dir, f"memorisation_voisins{tag}.png"))
            figure_hist(d_gen, d_test, os.path.join(fig_dir, f"memorisation_distances{tag}.png"), "pixels")
    return pd.DataFrame(rows)  # tableau avec une ligne par espace


def run(cfg, ckpt, clf_path, out_dir, device, method="ddim", steps=50, eta=0.0, guidance=None,
        spacing="uniform", n_per_class=None):
    """Génère des images, mesure la mémorisation, enregistre le CSV et les figures, puis renvoie le tableau."""
    from src.classifier import load_classifier  # chargement du classifieur d'évaluation
    from src.data import get_dataset, stack_images  # chargement des données et empilement en tenseur
    from src.evaluate import generate_for_eval  # génération d'images par classe
    from src.sample import load_model  # chargement du modèle de diffusion entraîné
    from src.train import trained_classes  # liste des classes vues à l'entraînement

    dcfg, ecfg = cfg["data"], cfg.get("eval", {})  # sections « data » et « eval » de la config
    classes = trained_classes(cfg)  # classes utilisées
    n = n_per_class or ecfg.get("n_per_class", 100)  # nombre d'images par classe
    guidance = ecfg.get("default_guidance", 2.0) if guidance is None else guidance  # échelle de guidance

    model, diffusion, _ = load_model(ckpt, device)  # réseau de débruitage et processus de diffusion
    clf = load_classifier(clf_path, device)  # classifieur pour l'espace des caractéristiques

    # jeu d'entraînement, avec les mêmes options que lors de l'entraînement du modèle
    train_ds = get_dataset(dcfg["dataset"], dcfg.get("root", "data/raw"), train=True, classes=classes,
                           max_images=dcfg.get("max_images"), seed=cfg.get("seed", 0))
    test_ds = get_dataset(dcfg["dataset"], dcfg.get("root", "data/raw"), train=False, classes=classes)  # test
    train, train_labels = stack_images(train_ds)  # tout l'entraînement : c'est là qu'une copie se cacherait
    # n images de test par classe
    test, test_labels = stack_images(test_ds, n_per_class=n, classes=classes, seed=1)

    # génération de n images par classe avec l'échantillonneur choisi
    gen, gen_labels, spi = generate_for_eval(model, diffusion, classes, n, ecfg.get("batch_size", 250),
                                             seed=cfg.get("seed", 0), method=method, steps=steps, eta=eta,
                                             guidance=guidance, spacing=spacing)
    # bilan
    print(f"{len(gen)} images générées ({method}, {steps} pas, w={guidance:g}) : {spi * 1000:.1f} ms/image")

    tag = f"_{cfg.get('experiment', 'exp')}_{method}{steps}"  # suffixe des noms de fichiers
    # calcul des indicateurs et des figures
    df = memorisation_report(gen, gen_labels, train, train_labels, test, test_labels, clf, device,
                             fig_dir=os.path.join(out_dir, "figures"), tag=tag)
    df.insert(0, "config", f"{method}-{steps}-w{guidance:g}")  # colonne qui décrit la configuration testée
    csv_path = os.path.join(out_dir, f"memorisation{tag}.csv")  # chemin du fichier de résultats
    os.makedirs(out_dir, exist_ok=True)  # crée le dossier de sortie si besoin
    df.to_csv(csv_path, index=False)  # enregistre le tableau en CSV
    print(df.to_string(index=False))  # affiche le tableau dans le terminal
    print(f"Résultats : {csv_path}")  # indique où se trouve le fichier
    return df  # renvoie le tableau


def main():
    """Point d'entrée en ligne de commande : lit les options puis lance l'analyse."""
    p = argparse.ArgumentParser()  # analyseur des arguments
    p.add_argument("--config", required=True)  # fichier de configuration YAML
    p.add_argument("--ckpt", required=True)  # poids du modèle de diffusion
    p.add_argument("--classifier", required=True)  # poids du classifieur d'évaluation
    p.add_argument("--method", default="ddim", choices=["ddpm", "ddim"])  # échantillonneur
    p.add_argument("--steps", type=int, default=50)  # nombre d'étapes de débruitage
    p.add_argument("--eta", type=float, default=0.0)  # part d'aléatoire de DDIM (0 = déterministe)
    p.add_argument("--guidance", type=float, default=None, help="par défaut : eval.default_guidance de la config")
    p.add_argument("--spacing", default="uniform", choices=["uniform", "quadratic"])  # espacement des étapes
    p.add_argument("--n-per-class", type=int, default=None)  # nombre d'images par classe
    p.add_argument("--out", default="results")  # dossier des résultats
    p.add_argument("--device", default="auto")  # matériel de calcul
    a = p.parse_args()  # lecture des arguments
    # lancement de l'analyse avec les options lues
    run(load_config(a.config), a.ckpt, a.classifier, a.out, get_device(a.device), a.method, a.steps, a.eta,
        a.guidance, a.spacing, a.n_per_class)


if __name__ == "__main__":  # exécuté seulement si le fichier est lancé directement
    main()  # appel du point d'entrée
