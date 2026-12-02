# Démo

Application web (Gradio) : on choisit une classe, la méthode (DDIM déterministe, DDIM stochastique, DDPM), le nombre d'étapes et l'échelle de guidance. L'application affiche les images générées et le temps de génération.

## Lancer

```bash
pip install gradio
python demo/app.py --ckpt checkpoints/fashion_small/last.pt
```

Ouvrir ensuite http://127.0.0.1:7860. Sur Colab, ajouter `--share` pour obtenir un lien public (ou lancer le notebook `notebooks/05_demo.ipynb`).

## Enregistrer la vidéo de la démo

Une vidéo courte (30 à 60 secondes) à déposer dans ce dossier, par exemple `demo/demo.mp4`.

- **Windows** : appuyer sur `Windows + G` (Xbox Game Bar) puis sur le bouton d'enregistrement, ou utiliser OBS Studio.
- **Mac** : `Maj + Cmd + 5`, puis « Enregistrer l'écran ».

Scénario conseillé :

1. Choisir une classe, DDIM déterministe, 5 étapes : montrer la rapidité et la qualité médiocre.
2. Passer à 20 puis 50 étapes : montrer l'amélioration et le temps qui augmente.
3. Comparer avec DDPM (1000 pas) : montrer la lenteur.
4. Faire varier la guidance (0, 2, 5) : montrer le respect de la classe et la perte de diversité.

Les fichiers vidéo peuvent être lourds : si besoin, les garder courts ou les mettre en lien (Drive) dans le README plutôt que dans le dépôt.
