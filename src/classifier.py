"""Ce fichier permet d'entraîner et d'utiliser un petit classifieur CNN qui sert uniquement à évaluer
les images générées par le modèle de diffusion.

Il est utilisé pour :
- la précision de classe des images générées (respect de la classe demandée),
- l'extraction de caractéristiques pour une distance de Fréchet (« FID-classifieur »)
  et pour la diversité.

Usage :
    python -m src.classifier --dataset fashion_mnist --out checkpoints/classifier_fashion.pt
"""
import argparse  # lecture des arguments de la ligne de commande
import os  # gestion des chemins et création des dossiers

import torch  # bibliothèque principale de calcul sur tenseurs (PyTorch)
import torch.nn as nn  # couches de réseaux de neurones
import torch.nn.functional as F  # fonctions sans paramètres (ici la perte d'entropie croisée)
from torch.utils.data import DataLoader  # découpe le jeu de données en mini-lots
from tqdm import tqdm  # barre de progression dans le terminal

from src.data import get_dataset, get_info  # chargement du jeu de données et de ses infos (canaux, classes)
from src.utils import get_device, set_seed  # choix du matériel (CPU/GPU) et graine aléatoire


class SmallCNN(nn.Module):
    """Petit réseau convolutif : un extracteur de caractéristiques suivi d'une tête de classification."""

    def __init__(self, in_channels=1, num_classes=10, feat_dim=128):
        """Construit les couches ; feat_dim est la taille du vecteur de caractéristiques."""
        super().__init__()  # initialisation de la classe parente nn.Module
        self.features = nn.Sequential(  # extracteur de caractéristiques empilé couche par couche
            # bloc 1 : 32 filtres 3x3, normalisation, activation, puis division de la taille par 2
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            # bloc 2 : 64 filtres, puis nouvelle division de la taille par 2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),  # bloc 3 : 128 filtres
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),  # moyenne sur toute l'image puis mise à plat en vecteur
            nn.Linear(128, feat_dim), nn.ReLU(),  # projection vers le vecteur de caractéristiques final
        )
        self.head = nn.Linear(feat_dim, num_classes)  # couche finale : un score (logit) par classe

    def forward(self, x, return_features=False):
        """Calcule les logits ; renvoie aussi les caractéristiques si return_features est vrai."""
        f = self.features(x)  # vecteur de caractéristiques de chaque image
        logits = self.head(f)  # scores de classe à partir des caractéristiques
        return (logits, f) if return_features else logits  # sortie selon le besoin de l'appelant


def train_classifier(dataset, root, out_path, epochs=3, batch_size=256, lr=1e-3, device=None, seed=0):
    """Entraîne le classifieur sur le jeu d'entraînement, mesure sa précision sur le test et l'enregistre."""
    set_seed(seed)  # graine fixée pour des résultats reproductibles
    device = device or get_device()  # matériel choisi automatiquement si aucun n'est donné
    info = get_info(dataset)  # informations sur le jeu de données (nombre de canaux, de classes)
    train_ds = get_dataset(dataset, root, train=True)  # images d'entraînement
    test_ds = get_dataset(dataset, root, train=False)  # images de test
    model = SmallCNN(info.channels, info.num_classes).to(device)  # création du réseau sur le bon matériel
    opt = torch.optim.Adam(model.parameters(), lr=lr)  # optimiseur Adam avec le taux d'apprentissage lr
    for epoch in range(epochs):  # boucle sur les époques (passages complets sur les données)
        model.train()  # mode entraînement (BatchNorm utilise les statistiques du lot)
        # parcours des mini-lots mélangés, avec une barre de progression
        for x, y in tqdm(DataLoader(train_ds, batch_size, shuffle=True), desc=f"classifieur {epoch + 1}/{epochs}"):
            x, y = x.to(device), y.to(device)  # envoi des images et des étiquettes sur le matériel
            loss = F.cross_entropy(model(x), y)  # perte d'entropie croisée entre prédictions et vraies classes
            opt.zero_grad()  # remise à zéro des gradients du pas précédent
            loss.backward()  # calcul des gradients par rétropropagation
            opt.step()  # mise à jour des poids du réseau
    acc = accuracy(model, test_ds, device)  # précision finale mesurée sur le jeu de test
    print(f"Précision du classifieur sur le test : {acc:.3f}")  # affichage du résultat
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)  # création du dossier de sortie si besoin
    # sauvegarde des poids, du nom du jeu de données et de la précision obtenue
    torch.save({"state_dict": model.state_dict(), "dataset": dataset, "test_acc": acc}, out_path)
    return model  # renvoie le modèle entraîné


@torch.no_grad()  # pas de calcul de gradient : évaluation seulement, plus rapide et moins de mémoire
def accuracy(model, ds, device, batch_size=512):
    """Renvoie la proportion d'images du jeu ds correctement classées par le modèle."""
    model.eval()  # mode évaluation (BatchNorm utilise ses statistiques apprises)
    correct = total = 0  # compteurs de bonnes réponses et d'images vues
    for x, y in DataLoader(ds, batch_size):  # parcours du jeu de données par lots
        pred = model(x.to(device)).argmax(1).cpu()  # classe prédite = indice du score le plus élevé
        correct += (pred == y).sum().item()  # ajout du nombre de bonnes prédictions du lot
        total += len(y)  # ajout du nombre d'images du lot
    return correct / total  # précision = bonnes réponses / total


def load_classifier(path, device):
    """Recharge un classifieur enregistré et le renvoie en mode évaluation."""
    ckpt = torch.load(path, map_location=device)  # lecture du fichier sauvegardé sur le bon matériel
    info = get_info(ckpt["dataset"])  # infos du jeu de données utilisé à l'entraînement
    model = SmallCNN(info.channels, info.num_classes).to(device)  # réseau vide de même architecture
    model.load_state_dict(ckpt["state_dict"])  # chargement des poids appris
    return model.eval()  # passage en mode évaluation avant de le renvoyer


@torch.no_grad()  # pas de gradient : simple passage avant
def features_and_logits(model, images, device, batch_size=500):
    """Renvoie les caractéristiques et les logits de toutes les images.

    Les images sont dans [-1, 1] (même normalisation que l'entraînement).
    """
    model.eval()  # mode évaluation
    feats, logits = [], []  # listes qui accumulent les résultats de chaque lot
    for i in range(0, len(images), batch_size):  # découpe des images en lots de batch_size
        lg, f = model(images[i:i + batch_size].to(device), return_features=True)  # logits et caractéristiques
        feats.append(f.cpu())  # caractéristiques ramenées sur CPU
        logits.append(lg.cpu())  # logits ramenés sur CPU
    return torch.cat(feats), torch.cat(logits)  # concaténation de tous les lots en deux tenseurs


def main():
    """Point d'entrée en ligne de commande : lit les options puis lance l'entraînement."""
    p = argparse.ArgumentParser()  # analyseur des arguments
    p.add_argument("--dataset", default="fashion_mnist")  # nom du jeu de données
    p.add_argument("--root", default="data/raw")  # dossier où sont stockées les données
    p.add_argument("--out", default="checkpoints/classifier_fashion.pt")  # fichier de sauvegarde du modèle
    p.add_argument("--epochs", type=int, default=3)  # nombre d'époques d'entraînement
    p.add_argument("--device", default="auto")  # matériel : auto, cpu, cuda ou mps
    a = p.parse_args()  # lecture effective des arguments
    train_classifier(a.dataset, a.root, a.out, a.epochs, device=get_device(a.device))  # lancement


if __name__ == "__main__":  # exécuté seulement si le fichier est lancé directement
    main()  # appel du point d'entrée
