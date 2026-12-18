# Licences et réflexion éthique

## 1. Licences

### Données

| Jeu | Origine | Licence / conditions | Remarque |
|---|---|---|---|
| Fashion-MNIST | Zalando Research (Xiao, Rasul, Vollgraf, 2017) | Licence MIT | 70 000 images 28×28 en niveaux de gris, 10 classes de vêtements. |
| CIFAR-10 (extension) | A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (2009) | Pas de licence formelle ; usage de recherche et d'enseignement, avec citation | 60 000 images couleur 32×32, 10 classes. |

Nous ne redistribuons pas les données : `data/download.py` les télécharge depuis la source, et `data/raw/` n'est pas versionné.

### Logiciels utilisés

Versions utilisées pour produire les résultats du dépôt (Mac M2, Python 3.12) ; licences relevées dans les métadonnées des paquets installés.

| Bibliothèque | Version | Licence |
|---|---|---|
| PyTorch | 2.16.0 | BSD-3 (avec des composants tiers sous Apache-2.0, MIT, BSD-2, etc.) |
| torchvision | 0.29.2 | BSD-3 |
| NumPy | 2.5.5 | BSD-3 |
| SciPy | 1.18.1 | BSD-3 |
| pandas | 3.1.2 | BSD-3 |
| Matplotlib | 3.11.2 | licence Matplotlib (de type PSF, permissive) |
| PyYAML | 6.0.5 | MIT |
| tqdm | 4.70.2 | MPL-2.0 et MIT |
| Pillow | 13.0.0 | MIT-CMU (HPND, permissive) |
| Gradio (démo) | 6.34.0 | Apache-2.0 |

Ces licences sont permissives : elles autorisent l'usage dans un projet académique, à condition de conserver les mentions de droit d'auteur. Aucune de ces bibliothèques n'est redistribuée dans le dépôt : `requirements.txt` les installe depuis leur source.

### Notre code et nos modèles

Le code du projet est un travail d'étudiants, publié sous **licence MIT** (fichier `LICENSE` à la racine du dépôt). Les poids du modèle sont entraînés uniquement sur Fashion-MNIST (et CIFAR-10 pour l'extension) ; ils héritent donc des conditions de ces jeux.

### Méthodes (références à citer)

- Ho, Jain, Abbeel (2020), *Denoising Diffusion Probabilistic Models* : DDPM.
- Song, Meng, Ermon (2021), *Denoising Diffusion Implicit Models* : DDIM.
- Nichol, Dhariwal (2021), *Improved Denoising Diffusion Probabilistic Models* : planning de bruit cosinus.
- Ho, Salimans (2022), *Classifier-Free Diffusion Guidance* : guidance sans classifieur.

## 2. Réflexion éthique

### Ce que ce projet est, et n'est pas

Nous générons des images 28×28 de vêtements. Le risque direct est très faible : ces images ne représentent pas de personnes et ne sont pas réalistes. Mais la technique est la même que celle de Stable Diffusion ou DALL·E, et les questions éthiques se posent surtout à cette échelle.

### Mésusage

- **Désinformation et hypertrucage** : les modèles de diffusion produisent des images réalistes de personnes, de lieux ou d'événements inventés. Plus la génération devient rapide (c'est précisément l'objet de la Partie 3 avec DDIM), plus la production en masse devient facile et peu coûteuse.
- **Usurpation et contenus non consentis** : générer l'image d'une personne réelle sans son accord.
- Notre modèle est trop petit pour ces usages, mais accélérer la génération sans réfléchir à ses conséquences est un choix qu'il faut nommer.

### Données d'entraînement

- **Droits d'auteur et consentement** : les grands modèles sont entraînés sur des images prises sur Internet, souvent sans accord de leurs auteurs. Fashion-MNIST vient de photos de produits de Zalando, publiées sous licence MIT ; c'est un cas simple, qui ne reflète pas la situation générale.
- **Mémorisation** : un modèle peut recopier des images d'entraînement. Nous la mesurons (`src/memorisation.py`) en comparant les images générées à leur plus proche voisin d'entraînement. Cette mesure n'est qu'un indice : un modèle peut ressembler à ses données sans les copier, et une copie partielle peut passer inaperçue.
- **Biais et représentativité** : Fashion-MNIST ne contient que des produits d'une seule enseigne, photographiés de façon uniforme, et seulement quelques catégories. Un modèle entraîné dessus ne dit rien de la diversité des vêtements dans le monde. CIFAR-10 est un sous-ensemble d'une collection d'images du web ; ses 10 classes sont très limitées. Notre sous-ensemble de 3 à 5 classes réduit encore la diversité.
- **Protection des personnes** : nos jeux ne contiennent pas de visages ni de données personnelles. Ce ne serait pas le cas d'un jeu de photos de personnes, qui exigerait consentement et précautions.

### Évaluation honnête

- Notre « FID-classifieur » utilise un classifieur maison : il compare nos configurations entre elles, mais n'est pas comparable aux FID publiés.
- Les résultats reposent sur peu d'images par configuration et une graine ; les différences faibles ne doivent pas être sur-interprétées.
- La guidance améliore le respect de la classe mais réduit la diversité : un gain sur un indicateur est une perte sur un autre. Il faut le dire dans les conclusions.

### Coût environnemental

L'entraînement et surtout l'évaluation (DDPM à 1000 pas) consomment de l'énergie. Nous limitons le coût par une limite de temps d'entraînement, un petit modèle et un sous-ensemble de données. Réduire le nombre de pas de génération (DDIM) diminue aussi l'énergie par image : c'est un argument en faveur de la génération accélérée.

### Bonnes pratiques retenues

1. Citer les sources de données, de méthodes et de bibliothèques.
2. Ne pas redistribuer les données ni des poids entraînés sur des données dont on n'a pas les droits.
3. Mesurer la mémorisation avant de publier un modèle.
4. Indiquer clairement qu'une image est générée par une IA lorsqu'elle est diffusée (démo, vidéo, rapport).
5. Documenter les limites du modèle (classes, taille d'image, qualité) dans la fiche du modèle.
