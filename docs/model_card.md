# Fiche du modèle : diffusion DDPM + U-Net compact (`fashion_small`)

## Description

| Élément | Valeur |
|---|---|
| Type | Modèle de diffusion débruiteur (DDPM, Ho et al. 2020), conditionné par la classe |
| Réseau | U-Net compact, **1,11 M paramètres** (`src/unet.py`) |
| Sortie du réseau | le bruit ε ajouté à l'image (prédiction de ε) |
| Entrées du réseau | image bruitée $x_t$ (1×28×28), pas de temps $t$, classe $y$ |
| Diffusion | T = 1000 pas, planning **cosinus** (Nichol & Dhariwal 2021) ; planning linéaire disponible |
| Perte | erreur quadratique moyenne entre le bruit ajouté et le bruit prédit |
| Conditionnement | guidance sans classifieur : 10 % des étiquettes remplacées par une classe « vide » à l'entraînement |
| Échantillonneurs | DDPM (1000 pas), DDIM (η = 0 ou 1, 10 à 100 pas, espacement uniforme ou quadratique) |
| Fichier | `checkpoints/fashion_small/last.pt` (non versionné, partagé par Drive) ; poids EMA utilisés pour générer |

### Architecture du U-Net

- Résolutions **28 → 14 → 7**, canaux **32 / 64 / 64**, un bloc résiduel par niveau à la descente, deux à la remontée.
- Bloc résiduel : GroupNorm, SiLU, convolution 3×3, ajout du plongement temps + classe, dropout 0,1.
- Auto-attention (4 têtes) au niveau 7×7 et au milieu du réseau.
- Connexions de saut entre descente et remontée.
- Plongement sinusoïdal du pas de temps (MLP), plongement de classe avec une classe « vide » en plus.
- Dernière convolution initialisée à zéro : le réseau prédit un bruit nul au départ.

Config : `configs/fashion_small.yaml` (`base_ch: 32`, `ch_mults: [1, 2, 2]`, `num_res_blocks: 1`, `attn_levels: [2]`).

## Données d'entraînement

Fashion-MNIST (licence MIT), 28×28 en niveaux de gris, **5 classes** (T-shirt, pantalon, basket, sac, bottine), **15 000 images** d'entraînement. Voir `data/README.md`.

## Entraînement

| Réglage | Valeur |
|---|---|
| Optimiseur | AdamW, lr 2e-4, batch 128, coupure du gradient à 1,0 |
| EMA des poids | taux 0,999 avec démarrage progressif `min(0,999, (1+n)/(10+n))` |
| Durée | 15 époques, 1 755 pas, **5,8 min** sur un Mac M2 (GPU Apple, MPS) |
| Perte finale | 0,081 (0,419 à la 1ʳᵉ époque) |
| Mémoire GPU | non mesurée sur MPS (le pic n'est enregistré que sur CUDA, colonne `gpu_mem_mb`) |

Historique : `results/entrainement/history_fashion_small.json`. Images par époque : `results/entrainement/epoch_XXX.png`.

## Évaluation

100 images générées par classe (500 au total), comparées à 400 images de test par classe. Temps mesurés sur Mac M2 (MPS), guidance w = 2 sauf mention.
Métriques calculées avec un petit CNN maison (`src/classifier.py`, précision 81 % sur le test complet à 10 classes, 86,6 % sur les vraies images des 5 classes) : le **FID-classifieur n'est pas comparable aux FID publiés**, il sert à comparer nos réglages entre eux.

| Configuration | ms / image | FID-clf ↓ | Précision ↑ | Diversité |
|---|---:|---:|---:|---:|
| Réel (borne haute) | – | 0,25 | 86,6 % | 5,02 |
| Gaussienne par pixel (borne basse) | – | 80,70 | 16,8 % | 1,67 |
| **DDPM, 1000 pas** | 561,8 | **2,00** | 97,2 % | 3,56 |
| DDIM η=1, 100 pas | 61,0 | 2,35 | 97,8 % | 3,52 |
| DDIM η=1, 50 pas | 32,6 | 2,81 | 99,0 % | 3,48 |
| DDIM η=1, 20 pas | 12,6 | 4,33 | 99,0 % | 3,23 |
| DDIM η=1, 10 pas | 6,7 | 6,01 | 99,8 % | 3,10 |
| DDIM η=0, 100 pas | 63,8 | 3,55 | 87,4 % | 5,20 |
| DDIM η=0, 50 pas | 30,6 | 3,80 | 89,6 % | 5,12 |
| DDIM η=0, 20 pas | 11,6 | 4,90 | 92,8 % | 4,90 |
| DDIM η=0, 10 pas | 5,6 | 6,86 | 93,8 % | 4,74 |
| DDIM η=0, 20 pas, quadratique | 12,1 | 5,09 | 92,4 % | 4,86 |
| DDIM η=0, 10 pas, quadratique | 5,9 | 8,37 | 89,8 % | 5,15 |

Guidance (DDIM η=0, 50 pas) :

| w | FID-clf ↓ | Précision ↑ | Diversité |
|---:|---:|---:|---:|
| 0 (sans classe) | 19,56 | 15,0 % | 10,62 |
| 1 | 9,36 | 67,4 % | 7,01 |
| 2 | 3,80 | 89,6 % | 5,12 |
| 3 | **3,30** | 94,8 % | 4,39 |
| 5 | 3,83 | 98,2 % | 3,88 |

Mémorisation (DDIM 50 pas, w = 2) : les images générées sont **plus loin** de leur plus proche voisin d'entraînement que les vraies images de test (ratio 1,15 en pixels, 1,18 en caractéristiques), et seulement 0,8 % / 1,2 % sont anormalement proches (≈ 5 % attendus pour du réel). **Aucun signe de copie.**

Toutes les valeurs : `results/metrics_fashion_small.csv`, `results/memorisation_fashion_small_ddim50.csv`, figures dans `results/figures/`.

## Usage prévu

Projet pédagogique : comprendre la diffusion et le compromis vitesse / qualité / diversité. **Ne pas utiliser** en production, ni pour produire des images présentées comme réelles.

## Limites

- Très faible résolution (28×28), 5 classes de vêtements seulement : le modèle ne sait rien faire d'autre.
- Le FID-classifieur dépend de notre petit CNN : valable pour comparer nos réglages, pas au-delà.
- La diversité mesurée dépasse parfois celle du réel (DDIM η=0) : une partie vient d'images moins nettes, pas seulement de variété utile.
- Une guidance forte améliore le respect de la classe mais réduit la diversité.
- Temps mesurés sur un Mac M2 : ils changent avec le matériel, mais les rapports entre configurations restent comparables.

## Matériel et coût

Entraînement et évaluation complète sur un MacBook M2 (MPS) : 5,8 min d'entraînement, environ 10 min d'évaluation (dont l'essentiel pour DDPM-1000). Sur un GPU Colab T4, compter des durées du même ordre ou plus courtes.
