"""Petit classifieur CNN utilisé UNIQUEMENT pour l'évaluation :
- précision de classe des images générées (respect de la classe demandée),
- extraction de caractéristiques pour une distance de Fréchet (« FID-classifieur »)
  et pour la diversité.

Usage :
    python -m src.classifier --dataset fashion_mnist --out checkpoints/classifier_fashion.pt
"""
import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import get_dataset, get_info
from src.utils import get_device, set_seed


class SmallCNN(nn.Module):
    def __init__(self, in_channels=1, num_classes=10, feat_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, feat_dim), nn.ReLU(),
        )
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x, return_features=False):
        f = self.features(x)
        logits = self.head(f)
        return (logits, f) if return_features else logits


def train_classifier(dataset, root, out_path, epochs=3, batch_size=256, lr=1e-3, device=None, seed=0):
    set_seed(seed)
    device = device or get_device()
    info = get_info(dataset)
    train_ds = get_dataset(dataset, root, train=True)
    test_ds = get_dataset(dataset, root, train=False)
    model = SmallCNN(info.channels, info.num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        for x, y in tqdm(DataLoader(train_ds, batch_size, shuffle=True), desc=f"classifieur {epoch + 1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    acc = accuracy(model, test_ds, device)
    print(f"Précision du classifieur sur le test : {acc:.3f}")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "dataset": dataset, "test_acc": acc}, out_path)
    return model


@torch.no_grad()
def accuracy(model, ds, device, batch_size=512):
    model.eval()
    correct = total = 0
    for x, y in DataLoader(ds, batch_size):
        pred = model(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += len(y)
    return correct / total


def load_classifier(path, device):
    ckpt = torch.load(path, map_location=device)
    info = get_info(ckpt["dataset"])
    model = SmallCNN(info.channels, info.num_classes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def features_and_logits(model, images, device, batch_size=500):
    """images dans [-1, 1] (même normalisation que l'entraînement)."""
    model.eval()
    feats, logits = [], []
    for i in range(0, len(images), batch_size):
        lg, f = model(images[i:i + batch_size].to(device), return_features=True)
        feats.append(f.cpu())
        logits.append(lg.cpu())
    return torch.cat(feats), torch.cat(logits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="fashion_mnist")
    p.add_argument("--root", default="data/raw")
    p.add_argument("--out", default="checkpoints/classifier_fashion.pt")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    train_classifier(a.dataset, a.root, a.out, a.epochs, device=get_device(a.device))


if __name__ == "__main__":
    main()
