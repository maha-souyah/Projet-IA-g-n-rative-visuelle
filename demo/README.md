# Démo

Application web (Gradio) : on choisit une classe, la méthode (DDIM déterministe, DDIM stochastique, DDPM), le nombre d'étapes et l'échelle de guidance. L'application affiche les images générées et le temps de génération.

## Lancer

```bash
pip install gradio
python demo/app.py --ckpt checkpoints/fashion_small/last.pt
```

Ouvrir ensuite http://127.0.0.1:7860. Sur Colab, ajouter `--share` pour obtenir un lien public (ou lancer le notebook `notebooks/05_demo.ipynb`).

## Vidéo

[`demo.mp4`](demo.mp4) (60 s, 0,4 Mo), enregistrée avec le modèle `fashion_small` sur un Mac M2. Scénario, classe « Bottine », 4 images :

1. DDIM déterministe, 5 étapes : rapide, images grossières.
2. 20 puis 50 étapes : les images s'améliorent, le temps augmente.
3. DDPM (1000 pas) : bonnes images, mais beaucoup plus lent.
4. Guidance 0 puis 5 : sans guidance la classe n'est pas respectée ; avec une forte guidance, elle l'est, mais les images se ressemblent davantage.

Les temps affichés dans la vidéo sont plus élevés que ceux du rapport, car l'enregistrement de l'écran utilisait la machine en même temps. Les temps de référence sont dans `results/metrics_fashion_small.csv`.

Pour enregistrer une nouvelle vidéo : `Maj + Cmd + 5` sur Mac, `Windows + G` sur Windows.
