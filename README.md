# Modèle de diffusion : comprendre la diffusion et accélérer la génération

**Auteurs :** Imane IDRISSI, Maha SOUYAH, Saad ZINE  
**Encadré par :** Dr. Mohammed El Hassouni

## Présentation

Ce projet consiste à construire un petit modèle de diffusion capable de générer des images, puis à réduire le nombre d'étapes nécessaires pour produire une image.

Un modèle de diffusion apprend à retirer progressivement du bruit d'une image. Pour générer une nouvelle image, on part d'un bruit aléatoire et le modèle le transforme, étape par étape, en une image réaliste. Cette génération est souvent lente, car elle demande beaucoup d'étapes. L'objectif du projet est de comprendre ce mécanisme et d'étudier comment générer plus vite sans trop perdre en qualité.

## Objectifs

- Commencer sur de petites images.
- Entraîner un U-Net compact.
- Comparer plusieurs manières de retirer progressivement le bruit.
- Étudier le compromis entre vitesse, qualité et diversité des images générées.

## Notions techniques

- **DDPM** : génération progressive en de nombreuses étapes, souvent lente.
- **DDIM** : génération plus rapide avec moins d'étapes.
- **Guidance** : renforce le respect de la classe demandée (par exemple « générer une chaussure »).

## Jeux de données

| Élément | Choix |
|---|---|
| Jeu principal | Fashion-MNIST : 60 000 images d'entraînement et 10 000 images de test, en niveaux de gris 28 x 28 |
| Extension possible | CIFAR-10 : images couleur 32 x 32, 50 000 pour l'entraînement et 10 000 pour le test |
| Préparation | Commencer avec 10 000 à 20 000 images et 3 à 5 classes, puis passer au jeu complet si l'entraînement reste dans le budget prévu |
| À éviter | Les grandes images (128 x 128) et les grands modèles |

## Démo

Application Gradio (`demo/app.py`) : on choisit une classe, une méthode (DDIM ou DDPM), un nombre d'étapes et la guidance ; elle affiche les images générées et le temps de génération. Vidéo de 60 s : [`demo/demo.mp4`](demo/demo.mp4). Lancement : voir [Commandes](#commandes-depuis-la-racine-du-dépôt) et `demo/README.md`.

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | Notebooks numérotés : données, baseline, modèle, évaluation, démo |
| `src/` | Code réutilisable du projet |
| `configs/` | Paramètres des expériences |
| `data/` | Script de téléchargement et fiche des données, sans données lourdes |
| `results/` | Figures, tableaux et exemples générés |
| `demo/` | Application simple et courte vidéo |
| `report/` | Rapport final (`rapport_final.pdf`, 10 pages), version Markdown (`rapport.md`) et présentation (`presentation_diffusion.pptx`, copie PDF) |
| `docs/` | Licences, fiche du modèle et réflexion éthique |

## Modèle

Un **modèle de diffusion DDPM** dont le réseau débruiteur est un **U-Net compact** (1,11 M paramètres), conditionné par le pas de temps et par la classe, avec guidance sans classifieur. Détails : `docs/model_card.md` et `notebooks/03_modele.ipynb`.

## Installation

Python 3.11 ou 3.12 (PyTorch n'est pas toujours disponible pour les versions plus récentes).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data/download.py
```

## Commandes (depuis la racine du dépôt)

```bash
# 1. Entraîner le modèle de diffusion (arrêt automatique après train.max_minutes)
python -m src.train --config configs/fashion_small.yaml          # -> checkpoints/fashion_small/last.pt

# 2. Entraîner le classifieur qui sert uniquement à l'évaluation
python -m src.classifier --dataset fashion_mnist --out checkpoints/classifier_fashion.pt

# 3. Évaluer DDPM / DDIM / guidance, puis vérifier la mémorisation
python -m src.evaluate --config configs/fashion_small.yaml \
    --ckpt checkpoints/fashion_small/last.pt --classifier checkpoints/classifier_fashion.pt
python -m src.memorisation --config configs/fashion_small.yaml \
    --ckpt checkpoints/fashion_small/last.pt --classifier checkpoints/classifier_fashion.pt

# 4. Images et GIF du débruitage
python -m src.sample --ckpt checkpoints/fashion_small/last.pt
python -m src.make_gif --ckpt checkpoints/fashion_small/last.pt --out results/generation.gif

# 5. Démo : choisir une classe et un nombre d'étapes, voir l'image et le temps
python demo/app.py --ckpt checkpoints/fashion_small/last.pt       # http://127.0.0.1:7860
```

Le modèle entraîné (`last.pt`) n'est pas dans le dépôt : il est partagé par Google Drive et se place dans `checkpoints/fashion_small/`.

## Résultats principaux (`fashion_small`)

5 classes, 15 000 images, 15 époques en **5,8 min** sur un Mac M2. Évaluation sur 500 images générées, guidance w = 2. FID-classifieur calculé avec notre petit CNN : utile pour comparer nos réglages, pas comparable aux FID publiés.

| Configuration | ms / image | FID-clf ↓ | Précision ↑ | Diversité |
|---|---:|---:|---:|---:|
| Réel (borne haute) | – | 0,25 | 86,6 % | 5,02 |
| DDPM, 1000 pas | 561,8 | 2,00 | 97,2 % | 3,56 |
| DDIM η=1, 100 pas | 61,0 | 2,35 | 97,8 % | 3,52 |
| DDIM η=1, 50 pas | 32,6 | 2,81 | 99,0 % | 3,48 |
| DDIM η=0, 50 pas | 30,6 | 3,80 | 89,6 % | 5,12 |
| DDIM η=1, 10 pas | 6,7 | 6,01 | 99,8 % | 3,10 |
| DDIM η=0, 10 pas | 5,6 | 6,86 | 93,8 % | 4,74 |
| Gaussienne par pixel (borne basse) | – | 80,70 | 16,8 % | 1,67 |

- **Vitesse** : DDIM 100 pas est **9 fois plus rapide** que DDPM pour une qualité proche (FID 2,35 contre 2,00) ; à 50 pas, 17 fois plus rapide (FID 2,81).
- **η = 1 contre η = 0** : η = 1 donne un meilleur FID et respecte mieux la classe ; η = 0 garde plus de diversité.
- **Espacement quadratique** : il n'aide pas ici (FID 8,37 contre 6,86 à 10 pas).
- **Guidance** : w = 0 ignore la classe (précision 15 %) ; w = 3 donne le meilleur FID (3,30) ; au-delà, la précision monte (98 % à w = 5) mais la diversité baisse.
- **Mémorisation** : les images générées ne sont pas plus proches des images d'entraînement que de vraies images de test : pas de copie.

Tableau complet : `results/metrics_fashion_small.csv` ; figures : `results/figures/` ; exemples : `results/samples/` ; rapport : `report/rapport_final.pdf` (version Markdown : `report/rapport.md`) ; présentation : `report/presentation_diffusion.pptx` (copie PDF : `report/presentation_diffusion.pdf`).
