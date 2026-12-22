"""Ce fichier permet d'évaluer le modèle de diffusion entraîné en mesurant le compromis
entre vitesse, qualité et diversité des images générées, puis de tracer les figures de résultats.

Pour chaque échantillonneur (DDPM, DDIM eta=0, DDIM eta=1, nombre d'étapes, espacement)
et chaque échelle de guidance, on mesure :
- temps par image (s) et NFE (nombre d'appels au réseau),
- FID-classifieur : distance de Fréchet entre caractéristiques (classifieur maison)
  d'images générées et d'images réelles de test (plus bas = mieux),
- précision de classe : la classe demandée est-elle reconnue ? (plus haut = mieux),
- diversité : distance moyenne entre paires d'images d'une même classe,
  dans l'espace des caractéristiques (à comparer au réel).

Remarque : ce FID n'est pas comparable aux FID publiés (Inception) ; il sert à
comparer nos configurations entre elles.

Usage :
    python -m src.evaluate --config configs/fashion_small.yaml \
        --ckpt checkpoints/fashion_small/last.pt --classifier checkpoints/classifier_fashion.pt
"""
import argparse  # lecture des arguments de la ligne de commande
import os  # gestion des chemins et des dossiers
import time  # mesure du temps de génération

import numpy as np  # calcul numérique (moyennes, covariances, trace)
import pandas as pd  # tableau de résultats et export CSV
import torch  # calcul sur tenseurs
from scipy import linalg  # algèbre linéaire : racine carrée de matrice pour le FID
from torchvision.utils import save_image  # enregistrement d'une grille d'images en PNG

from src.baseline import gaussian_pixel_baseline, real_baseline  # références : images réelles et bruit gaussien
from src.classifier import features_and_logits, load_classifier  # classifieur d'évaluation
from src.data import get_dataset, get_info, stack_images  # chargement et empilement des données
from src.sample import load_model  # chargement du modèle de diffusion entraîné
from src.train import trained_classes  # classes vues à l'entraînement
from src.utils import get_device, load_config, synchronize, to_unit_range  # outils divers


# --------------------------------------------------------------------------- métriques
def _sqrtm(m):
    """Racine carrée matricielle, compatible avec les anciennes et les nouvelles versions de SciPy
    (l'option disp a été supprimée dans les versions récentes)."""
    try:  # essai avec l'ancienne signature
        out = linalg.sqrtm(m, disp=False)  # anciennes versions : renvoie (racine, erreur)
    except TypeError:  # l'option disp n'existe plus dans cette version
        out = linalg.sqrtm(m)  # nouvelles versions : renvoie seulement la racine
    return out[0] if isinstance(out, tuple) else out  # garde uniquement la matrice racine


def frechet_distance(f1, f2):
    """Distance de Fréchet entre deux nuages de caractéristiques, chacun modélisé par une gaussienne."""
    f1, f2 = f1.double().numpy(), f2.double().numpy()  # passage en double précision et en tableaux NumPy
    mu1, mu2 = f1.mean(0), f2.mean(0)  # moyennes des deux ensembles
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)  # matrices de covariance
    covmean = _sqrtm(s1 @ s2)  # racine carrée du produit des covariances
    if not np.isfinite(covmean).all():  # résultat instable numériquement (valeurs infinies ou NaN)
        eps = np.eye(s1.shape[0]) * 1e-6  # petite valeur ajoutée sur la diagonale
        covmean = _sqrtm((s1 + eps) @ (s2 + eps))  # nouveau calcul, plus stable
    covmean = covmean.real  # supprime la petite partie imaginaire due aux arrondis
    # formule : ||mu1 - mu2||² + Tr(S1 + S2 - 2 * racine(S1 S2))
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def mean_pairwise_distance(f):
    """Distance moyenne entre toutes les paires de vecteurs de f (mesure de diversité)."""
    n = len(f)  # nombre de vecteurs
    if n < 2:  # moins de deux éléments : aucune paire possible
        return float("nan")  # valeur indéfinie
    d = torch.cdist(f, f)  # matrice de toutes les distances deux à deux
    return float(d.sum() / (n * (n - 1)))  # moyenne hors diagonale (la diagonale vaut 0)


def compute_metrics(clf, images, labels, real_feats, device):
    """Calcule FID-classifieur, précision de classe et diversité pour un ensemble d'images."""
    feats, logits = features_and_logits(clf, images, device)  # caractéristiques et scores du classifieur
    acc = float((logits.argmax(1) == labels).float().mean())  # part d'images reconnues dans la bonne classe
    # diversité : distance moyenne entre paires, calculée classe par classe puis moyennée
    div = np.mean([mean_pairwise_distance(feats[labels == c]) for c in labels.unique()])
    # dictionnaire des trois métriques
    return {"fid_clf": frechet_distance(feats, real_feats), "class_acc": acc, "diversity": float(div)}


# --------------------------------------------------------------------------- génération
def generate_for_eval(model, diffusion, classes, n_per_class, batch_size, seed=0, **kw):
    """Génère n_per_class images par classe et mesure le temps moyen par image."""
    labels = torch.tensor(classes).repeat_interleave(n_per_class)  # étiquettes : chaque classe répétée n fois
    out, total = [], 0.0  # images produites et temps total cumulé
    for k, i in enumerate(range(0, len(labels), batch_size)):  # génération par lots
        y = labels[i:i + batch_size]  # classes demandées pour ce lot
        synchronize(diffusion.device)  # attend la fin des calculs GPU en cours pour un chronométrage juste
        t0 = time.perf_counter()  # début du chronomètre
        x = diffusion.sample(model, len(y), y=y, seed=seed + k, **kw)  # génération du lot d'images
        synchronize(diffusion.device)  # attend la fin réelle de la génération
        total += time.perf_counter() - t0  # ajoute la durée du lot
        out.append(x.cpu())  # stocke les images sur CPU
    return torch.cat(out), labels, total / len(labels)  # images, étiquettes et secondes par image


def _label(s):
    """Renvoie (nom de la config, famille de courbes)."""
    if s["method"] == "ddpm" and s.get("steps", 1000) >= 1000:  # DDPM complet avec toutes les étapes
        return "DDPM-1000", "DDPM"
    eta = 1.0 if s["method"] == "ddpm" else s.get("eta", 0.0)  # DDPM raccourci équivaut à DDIM avec eta = 1
    sp = "" if s.get("spacing", "uniform") == "uniform" else "-quad"  # suffixe si espacement quadratique
    family = f"DDIM(eta={eta:g}){sp}"  # nom de la famille de courbes
    return f"DDIM(eta={eta:g})-{s['steps']}{sp}", family  # nom complet incluant le nombre d'étapes


# --------------------------------------------------------------------------- figures
def make_figures(df, fig_dir):
    """Trace les figures vitesse/qualité, étapes/précision/diversité et effet de la guidance."""
    import matplotlib  # bibliothèque de figures
    matplotlib.use("Agg")  # rendu sans fenêtre, directement dans des fichiers
    import matplotlib.pyplot as plt  # interface de tracé

    os.makedirs(fig_dir, exist_ok=True)  # crée le dossier des figures si besoin
    samp = df[df.group == "sampler"]  # lignes des échantillonneurs
    ref = df[df.group == "baseline"]  # lignes des références

    # 1) vitesse vs qualité
    fig, ax = plt.subplots(figsize=(6, 4))  # une zone de tracé
    for fam, d in samp.groupby("family"):  # une courbe par famille d'échantillonneur
        d = d.sort_values("steps")  # points rangés par nombre d'étapes
        ax.plot(d.sec_per_image * 1000, d.fid_clf, "o-", label=fam)  # temps (ms) en x, FID en y
        for _, r in d.iterrows():  # pour chaque point
            # écrit le nombre d'étapes à côté du point
            ax.annotate(str(int(r.steps)), (r.sec_per_image * 1000, r.fid_clf), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    for _, r in ref[ref.config == "réel"].iterrows():  # la référence gaussienne écraserait l'échelle
        ax.axhline(r.fid_clf, ls="--", lw=0.8, color="gray", label="réel (borne haute)")  # ligne du FID réel
    ax.set_xscale("log")  # échelle logarithmique pour le temps
    ax.set_xlabel("temps par image (ms, échelle log)")  # légende de l'axe x
    ax.set_ylabel("FID-classifieur (↓)")  # légende de l'axe y
    ax.set_title("Vitesse vs qualité")  # titre
    ax.legend(fontsize=8)  # légende
    fig.tight_layout()  # ajuste les espacements
    fig.savefig(os.path.join(fig_dir, "vitesse_vs_qualite.png"), dpi=150)  # enregistre la figure
    plt.close(fig)  # libère la mémoire

    # 2) étapes vs précision et diversité
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))  # deux graphiques côte à côte
    for fam, d in samp.groupby("family"):  # une courbe par famille
        d = d.sort_values("steps")  # tri par nombre d'étapes
        axes[0].plot(d.steps, d.class_acc, "o-", label=fam)  # précision selon le nombre d'étapes
        axes[1].plot(d.steps, d.diversity, "o-", label=fam)  # diversité selon le nombre d'étapes
    real = ref[ref.config == "réel"]  # ligne de la référence réelle
    if len(real):  # si la référence existe
        # diversité des vraies images
        axes[1].axhline(real.diversity.iloc[0], ls="--", color="gray", label="réel")
    for a, t in zip(axes, ["précision de classe (↑)", "diversité"]):  # mise en forme commune
        a.set_xscale("log")  # échelle logarithmique pour les étapes
        a.set_xlabel("nombre d'étapes")  # légende de l'axe x
        a.set_title(t)  # titre du graphique
        a.legend(fontsize=8)  # légende
    fig.tight_layout()  # ajuste les espacements
    fig.savefig(os.path.join(fig_dir, "etapes_precision_diversite.png"), dpi=150)  # enregistre
    plt.close(fig)  # libère la mémoire

    # 3) guidance
    g = df[df.group == "guidance"].sort_values("guidance")  # lignes du balayage de guidance, triées par w
    if len(g):  # seulement si un balayage a été fait
        fig, ax1 = plt.subplots(figsize=(6, 4))  # zone de tracé principale
        ax1.plot(g.guidance, g.class_acc, "o-", color="tab:blue", label="précision")  # précision selon w
        ax1.set_xlabel("échelle de guidance w")  # légende de l'axe x
        ax1.set_ylabel("précision de classe", color="tab:blue")  # axe y de gauche
        ax2 = ax1.twinx()  # second axe y à droite, avec le même axe x
        ax2.plot(g.guidance, g.diversity, "s-", color="tab:orange", label="diversité")  # diversité selon w
        # FID ramené à l'échelle de la diversité pour tenir sur le même axe
        ax2.plot(g.guidance, g.fid_clf / g.fid_clf.max() * g.diversity.max(), ":", color="gray",
                 label="FID (normalisé)")
        ax2.set_ylabel("diversité", color="tab:orange")  # axe y de droite
        ax1.set_title("Guidance : respect de la classe vs diversité")  # titre
        fig.legend(loc="lower center", ncol=3, fontsize=8)  # légende commune en bas
        fig.tight_layout(rect=(0, 0.07, 1, 1))  # laisse de la place en bas pour la légende
        fig.savefig(os.path.join(fig_dir, "guidance.png"), dpi=150)  # enregistre
        plt.close(fig)  # libère la mémoire


# --------------------------------------------------------------------------- principal
def run(cfg, ckpt, clf_path, out_dir, device):
    """Évalue les références, chaque échantillonneur et chaque guidance, puis enregistre CSV et figures."""
    ecfg = cfg["eval"]  # section « eval » de la configuration
    dcfg = cfg["data"]  # section « data » de la configuration
    classes = trained_classes(cfg)  # classes utilisées
    n = ecfg.get("n_per_class", 100)  # images générées par classe
    bs = ecfg.get("batch_size", 250)  # taille des lots de génération
    w0 = ecfg.get("default_guidance", 2.0)  # guidance utilisée pour comparer les échantillonneurs
    exp = cfg.get("experiment", "exp")  # nom de l'expérience (pour les noms de fichiers)
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)  # dossier des grilles d'exemples

    model, diffusion, _ = load_model(ckpt, device)  # modèle de diffusion et processus associé
    clf = load_classifier(clf_path, device)  # classifieur d'évaluation

    # images réelles de test : référence pour le FID
    test = get_dataset(dcfg["dataset"], dcfg.get("root", "data/raw"), train=False, classes=classes)
    real_imgs, _ = stack_images(test, n_per_class=ecfg.get("n_real_per_class", 400), classes=classes)
    real_feats, _ = features_and_logits(clf, real_imgs, device)  # caractéristiques des images réelles

    # jeu d'entraînement, utilisé pour construire les références
    train_ds = get_dataset(dcfg["dataset"], dcfg.get("root", "data/raw"), train=True, classes=classes,
                           max_images=dcfg.get("max_images"), seed=cfg.get("seed", 0))
    rows = []  # lignes du tableau de résultats

    # Références : vraies images (meilleur score possible) et bruit gaussien par pixel (score très mauvais)
    for name, (imgs, labels) in {
        "réel": real_baseline(train_ds, classes, n),
        "gaussienne/pixel": gaussian_pixel_baseline(train_ds, classes, n),
    }.items():
        m = compute_metrics(clf, imgs, labels, real_feats, device)  # métriques de la référence
        # ajout d'une ligne (pas de temps ni de NFE pour une référence)
        rows.append({"group": "baseline", "config": name, "family": name, "steps": 0, "guidance": None,
                     "nfe": 0, "sec_per_image": None, **m})
        print(f"[référence] {name:20s} {m}")  # affichage

    def evaluate_one(s, guidance, group):
        """Génère avec un échantillonneur et une guidance donnés, mesure et enregistre les résultats."""
        # paramètres passés à l'échantillonneur, avec des valeurs par défaut
        kw = dict(method=s["method"], steps=s.get("steps", 50), eta=s.get("eta", 0.0),
                  guidance=guidance, spacing=s.get("spacing", "uniform"))
        # génération des images et temps moyen par image
        imgs, labels, spi = generate_for_eval(model, diffusion, classes, n, bs, seed=cfg.get("seed", 0), **kw)
        m = compute_metrics(clf, imgs, labels, real_feats, device)  # métriques de qualité
        label, family = _label(s)  # nom lisible de la configuration
        steps = min(s.get("steps", diffusion.T), diffusion.T)  # étapes réelles, au plus T
        row = {"group": group, "config": label, "family": family,  # ligne de résultats
               "steps": steps, "guidance": guidance,
               "nfe": diffusion.nfe(steps, y=labels, guidance=guidance), "sec_per_image": spi, **m}
        rows.append(row)  # ajout au tableau
        # indices des 8 premières images de chaque classe pour une grille d'exemples
        grid_idx = torch.cat([torch.arange(c * n, c * n + 8) for c in range(len(classes))])
        # enregistrement de la grille : une ligne de 8 images par classe
        save_image(to_unit_range(imgs[grid_idx]),
                   os.path.join(out_dir, "samples", f"{group}_{label}_w{guidance:g}.png"), nrow=8)
        print(f"[{group}] {label:22s} w={guidance:<4g} {spi * 1000:8.1f} ms/img  {m}")  # affichage

    for s in ecfg.get("samplers", []):  # chaque échantillonneur listé dans la config
        evaluate_one(s, w0, "sampler")  # évalué avec la guidance par défaut
    gs = ecfg.get("guidance_sweep")  # balayage de guidance éventuel
    if gs:  # si défini dans la config
        for w in gs["scales"]:  # chaque échelle de guidance
            evaluate_one(gs, w, "guidance")  # évaluée avec le même échantillonneur

    df = pd.DataFrame(rows)  # conversion des résultats en tableau
    csv_path = os.path.join(out_dir, f"metrics_{exp}.csv")  # chemin du fichier CSV
    df.to_csv(csv_path, index=False)  # enregistrement
    make_figures(df, os.path.join(out_dir, "figures"))  # tracé des figures
    print(f"Résultats : {csv_path}")  # indique où se trouvent les résultats
    return df  # renvoie le tableau


def main():
    """Point d'entrée en ligne de commande : lit les options puis lance l'évaluation."""
    p = argparse.ArgumentParser()  # analyseur des arguments
    p.add_argument("--config", required=True)  # fichier de configuration YAML
    p.add_argument("--ckpt", required=True)  # poids du modèle de diffusion
    p.add_argument("--classifier", required=True)  # poids du classifieur d'évaluation
    p.add_argument("--out", default="results")  # dossier des résultats
    p.add_argument("--device", default="auto")  # matériel de calcul
    a = p.parse_args()  # lecture des arguments
    run(load_config(a.config), a.ckpt, a.classifier, a.out, get_device(a.device))  # lancement


if __name__ == "__main__":  # exécuté seulement si le fichier est lancé directement
    main()  # appel du point d'entrée
