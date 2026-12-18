# Rapport : comprendre et accélérer la diffusion

## 1. Objectif

Construire un petit modèle de diffusion qui **génère des images** de vêtements selon la classe demandée, puis **réduire le nombre d'étapes** nécessaires pour générer une image. On étudie le compromis entre **vitesse**, **qualité** et **diversité**, ainsi que l'effet de la **guidance**.

## 2. Données

Fashion-MNIST (Zalando, licence MIT) : images 28×28 en niveaux de gris. Comme conseillé, on commence petit : **5 classes** (T-shirt, pantalon, basket, sac, bottine) et **15 000 images** d'entraînement. Les configurations du jeu complet (`configs/fashion_full.yaml`) et de CIFAR-10 (`configs/cifar10.yaml`) sont prêtes pour la suite. Détails : `data/README.md`, notebook `01_donnees`.

## 3. Méthode

### 3.1 Diffusion (DDPM)

- **Bruitage** : en T = 1000 pas, on ajoute du bruit gaussien jusqu'à obtenir du bruit pur. Formule directe : $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$.
- **Planning du bruit cosinus** (Nichol & Dhariwal 2021) : il détruit l'image plus progressivement que le planning linéaire (Ho et al. 2020), voir notebook `03_modele`.
- **Apprentissage** : le réseau $\varepsilon_\theta(x_t, t, y)$ apprend à retrouver le bruit ajouté (perte MSE).
- **Génération** : on part d'un bruit pur et on retire le bruit pas à pas.

### 3.2 Architecture : U-Net compact

1,11 M paramètres. Résolutions 28 → 14 → 7, canaux 32 / 64 / 64, blocs résiduels (GroupNorm, SiLU, convolution), auto-attention à 7×7, connexions de saut entre descente et remontée. Le pas de temps (plongement sinusoïdal) et la classe (plongement appris) sont ajoutés dans chaque bloc résiduel. Les poids utilisés pour générer sont une moyenne exponentielle (EMA) des poids d'entraînement.

### 3.3 Manières de retirer le bruit (comparées)

| Méthode | Principe | Étapes |
|---|---|---|
| DDPM | stochastique, parcourt toute la chaîne inverse | 1000 |
| DDIM η = 0 | déterministe, saute des pas de temps | 10 à 100 |
| DDIM η = 1 | stochastique sur les pas conservés | 10 à 100 |
| Espacement quadratique | pas plus serrés près de t = 0 | 10, 20 |

### 3.4 Guidance sans classifieur

À l'entraînement, 10 % des étiquettes sont remplacées par une classe « vide ». À la génération :
$\hat\varepsilon = \varepsilon_\theta(x_t, \varnothing) + w\,(\varepsilon_\theta(x_t, y) - \varepsilon_\theta(x_t, \varnothing))$. Avec w > 1, chaque pas coûte deux appels au réseau.

### 3.5 Évaluation

Pour chaque réglage, 100 images par classe, comparées à 400 vraies images de test par classe :

- **Qualité** : FID-classifieur, distance de Fréchet entre les caractéristiques (petit CNN maison) des images générées et réelles. Plus bas = mieux. Pas comparable aux FID publiés.
- **Respect de la classe** : précision du classifieur sur les images générées.
- **Diversité** : distance moyenne entre paires d'images d'une même classe.
- **Vitesse** : temps par image et nombre d'appels au réseau.
- **Références** : vraies images (borne haute) et gaussienne par pixel (borne basse), notebook `02_baseline`.

## 4. Entraînement

15 époques (1 755 pas), batch 128, AdamW (lr 2e-4), **5,8 min** sur un Mac M2 (GPU Apple, MPS). La perte passe de 0,419 à la 1ʳᵉ époque à 0,081 à la 15ᵉ ; elle chute surtout pendant la première époque. Les silhouettes apparaissent dès l'époque 5 ; les détails s'affinent ensuite (`results/entrainement/epoch_XXX.png`).

**Problème rencontré et corrigé** : avec une EMA de taux 0,999 et un entraînement aussi court, la moyenne gardait environ 17 % des poids aléatoires du départ ; les poids EMA donnaient du bruit alors que les poids bruts donnaient de bonnes images. On a ajouté un démarrage progressif du taux, `min(0,999, (1+n)/(10+n))`.

## 5. Résultats

Guidance w = 2, temps mesurés sur Mac M2. Tableau complet : `results/metrics_fashion_small.csv`.

| Configuration | ms / image | FID-clf ↓ | Précision ↑ | Diversité |
|---|---:|---:|---:|---:|
| Réel (borne haute) | – | 0,25 | 86,6 % | 5,02 |
| **DDPM, 1000 pas** | 585,9 | **2,00** | 97,2 % | 3,56 |
| DDIM η=1, 100 pas | 58,8 | 2,35 | 97,8 % | 3,52 |
| DDIM η=1, 50 pas | 29,8 | 2,81 | 99,0 % | 3,48 |
| DDIM η=1, 20 pas | 12,2 | 4,33 | 99,0 % | 3,23 |
| DDIM η=1, 10 pas | 6,2 | 6,01 | 99,8 % | 3,10 |
| DDIM η=0, 100 pas | 64,8 | 3,55 | 87,4 % | 5,20 |
| DDIM η=0, 50 pas | 36,0 | 3,80 | 89,6 % | 5,12 |
| DDIM η=0, 20 pas | 12,5 | 4,90 | 92,8 % | 4,90 |
| DDIM η=0, 10 pas | 6,1 | 6,86 | 93,8 % | 4,74 |
| DDIM η=0, 20 pas, quadratique | 11,9 | 5,09 | 92,4 % | 4,86 |
| DDIM η=0, 10 pas, quadratique | 5,9 | 8,37 | 89,8 % | 5,15 |
| Gaussienne par pixel (borne basse) | – | 80,70 | 16,8 % | 1,67 |

![Vitesse contre qualité](../results/figures/vitesse_vs_qualite.png)

Guidance (DDIM η = 0, 50 pas) :

| w | FID-clf ↓ | Précision ↑ | Diversité |
|---:|---:|---:|---:|
| 0 | 19,56 | 15,0 % | 10,62 |
| 1 | 9,36 | 67,4 % | 7,01 |
| 2 | 3,80 | 89,6 % | 5,12 |
| 3 | **3,30** | 94,8 % | 4,39 |
| 5 | 3,83 | 98,2 % | 3,88 |

![Guidance](../results/figures/guidance.png)

### Réponses aux questions

1. **Combien d'étapes faut-il ?** Avec DDIM η = 1, 100 pas donnent un FID de 2,35 contre 2,00 pour DDPM-1000, pour un temps **10 fois plus court** ; 50 pas restent proches (2,81) pour un temps **20 fois plus court**. En dessous de 20 pas, la qualité se dégrade nettement (FID ≈ 6 à 10 pas).
2. **η = 0 ou η = 1 ?** η = 1 donne un meilleur FID à tous les nombres de pas et respecte mieux la classe (≈ 99 %). η = 0 produit des images plus variées, mais une partie de cette « diversité » vient d'images moins nettes, d'où un FID moins bon et une précision plus faible.
3. **Espacement quadratique ?** Il n'aide pas avec notre planning cosinus : FID 8,37 contre 6,86 à 10 pas, et 5,09 contre 4,90 à 20 pas. Le planning cosinus répartit déjà mieux le bruit, et resserrer les pas près de t = 0 en laisse trop peu pour la phase où la forme se construit.
4. **Quelle guidance ?** Sans guidance de classe (w = 0), le modèle génère des vêtements quelconques (précision 15 %, ≈ hasard sur 5 classes). w = 3 donne le meilleur FID (3,30) avec 95 % de précision. Au-delà (w = 5), la classe est presque toujours respectée (98 %) mais la diversité baisse et le FID remonte : c'est le compromis **respect de la classe / diversité**.

### Mémorisation

Pour chaque image générée (DDIM 50 pas, w = 2), on cherche l'image d'entraînement la plus proche, et on compare avec de vraies images de test. Les images générées sont **plus loin** de l'entraînement que les images de test (ratio 1,15 en pixels, 1,18 en caractéristiques), et seulement 0,8 % (pixels) et 1,2 % (caractéristiques) sont anormalement proches, contre ≈ 5 % attendus pour des images réelles. **Le modèle ne recopie pas ses données d'entraînement.** Figures : `results/figures/memorisation_*.png`.

## 6. Discussion

- **Compromis vitesse / qualité** : le gain de vitesse de DDIM est réel et important ; 50 à 100 pas suffisent pour une qualité proche de DDPM.
- **Compromis qualité / diversité** : DDPM, DDIM η = 1 et une forte guidance donnent des images nettes et conformes à la classe, mais moins variées que les vraies images (3,5 contre 5,0).
- **Limites** : FID calculé avec un petit CNN maison (précision 81 % sur les 10 classes de test, 86,6 % sur les vraies images des 5 classes) ; un seul entraînement court, pas de répétitions avec d'autres graines ; temps mesurés sur un seul matériel.

## 7. Coût de calcul

| Étape | Matériel | Durée |
|---|---|---|
| Entraînement `fashion_small` (15 époques) | Mac M2, MPS | 5,8 min |
| Classifieur d'évaluation (3 époques) | Mac M2, MPS | quelques minutes |
| Évaluation complète (16 réglages, dont DDPM-1000) | Mac M2, MPS | ≈ 10 min |

La mémoire GPU n'est enregistrée que sur CUDA : sur Colab, elle apparaît dans `history.json` (`gpu_mem_mb`).

## 8. Conclusion et pistes

Un U-Net de 1,1 M de paramètres, entraîné en 6 minutes, suffit à générer des vêtements reconnaissables par classe. DDIM réduit le temps de génération d'un facteur 10 à 20 avec une perte de qualité limitée, et la guidance règle le compromis entre respect de la classe et diversité.

Pistes : passer au jeu complet (`configs/fashion_full.yaml`), puis à CIFAR-10 ; essayer des échantillonneurs plus récents (DPM-Solver), la distillation progressive ou les modèles de cohérence pour descendre sous 10 pas.

## Références

- Ho, Jain, Abbeel (2020). *Denoising Diffusion Probabilistic Models*.
- Song, Meng, Ermon (2021). *Denoising Diffusion Implicit Models*.
- Nichol, Dhariwal (2021). *Improved Denoising Diffusion Probabilistic Models*.
- Ho, Salimans (2022). *Classifier-Free Diffusion Guidance*.
- Xiao, Rasul, Vollgraf (2017). *Fashion-MNIST*.

Licences et éthique : `docs/licences_et_ethique.md`.
