# Modèle de diffusion : comprendre la diffusion et accélérer la génération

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

## Démo prévue

Une application simple où l'on choisit une classe et un nombre d'étapes, puis qui affiche l'image générée et le temps de génération.

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | Notebooks numérotés : données, baseline, modèle, évaluation, démo |
| `src/` | Code réutilisable du projet |
| `configs/` | Paramètres des expériences |
| `data/` | Script de téléchargement et fiche des données, sans données lourdes |
| `results/` | Figures, tableaux et exemples générés |
| `demo/` | Application simple et courte vidéo |
| `report/` | Rapport final |
| `docs/` | Licences, fiche du modèle et réflexion éthique |

## État du projet

Le projet est en cours. Les dossiers sont créés et seront remplis au fur et à mesure. Les instructions d'installation, les commandes de lancement et les résultats principaux seront ajoutés à ce README dès qu'ils seront disponibles.
