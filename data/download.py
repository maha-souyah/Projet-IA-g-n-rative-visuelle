"""Télécharge Fashion-MNIST (et CIFAR-10 en option) dans data/raw/.

Usage :
    python data/download.py                 # Fashion-MNIST (~30 Mo)
    python data/download.py --cifar10       # + CIFAR-10 (~170 Mo)
"""
import argparse

from torchvision import datasets

p = argparse.ArgumentParser()
p.add_argument("--root", default="data/raw")
p.add_argument("--cifar10", action="store_true")
a = p.parse_args()

for train in (True, False):
    datasets.FashionMNIST(a.root, train=train, download=True)
    if a.cifar10:
        datasets.CIFAR10(a.root, train=train, download=True)
print(f"Données prêtes dans {a.root}")
