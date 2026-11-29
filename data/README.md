# Fiche des données

Les données ne sont **pas** stockées dans le projet. `python data/download.py` les télécharge dans `data/raw/`.

## Fashion-MNIST (jeu principal)

| Élément | Valeur |
|---|---|
| Source | Zalando Research, https://github.com/zalandoresearch/fashion-mnist |
| Licence | MIT |
| Taille | 60 000 images d'entraînement, 10 000 de test |
| Format | niveaux de gris 28 × 28, 10 classes équilibrées |
| Classes | 0 T-shirt/haut, 1 Pantalon, 2 Pull, 3 Robe, 4 Manteau, 5 Sandale, 6 Chemise, 7 Basket, 8 Sac, 9 Bottine |
| Prétraitement | `ToTensor` puis normalisation vers [-1, 1] |

**Sous-ensemble de départ** (`configs/fashion_small.yaml`) : 5 classes visuellement distinctes (0, 1, 7, 8, 9), 15 000 images tirées au hasard avec une graine fixe.

## CIFAR-10 (extension)

| Élément | Valeur |
|---|---|
| Source | A. Krizhevsky, https://www.cs.toronto.edu/~kriz/cifar.html |
| Licence | pas de licence explicite : usage de recherche, citer Krizhevsky (2009) |
| Taille | 50 000 images d'entraînement, 10 000 de test |
| Format | couleur 32 × 32, 10 classes |
| Prétraitement | retournement horizontal aléatoire, normalisation vers [-1, 1] |

## Limites connues
- Images très petites et centrées : elles ne représentent pas de vraies photos de vêtements.
- Fashion-MNIST reflète un catalogue de mode d'une seule entreprise (styles, culture).
- Certaines classes se ressemblent (Chemise / T-shirt / Pull) : elles sont plus difficiles à générer et à classer.
