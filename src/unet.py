"""Ce fichier permet de définir le réseau de neurones utilisé par le modèle de diffusion : un U-Net
compact qui prédit le bruit contenu dans une image, conditionné par le pas de temps et par la classe.
"""
import math  # constantes et fonctions mathématiques (log)

import torch  # tenseurs et opérations de base
from torch import nn  # couches de réseaux de neurones
import torch.nn.functional as F  # fonctions sans paramètres (activations, interpolation…)


def timestep_embedding(t, dim):
    """Encodage sinusoïdal du pas de temps t (Vaswani et al., 2017), forme (B, dim)."""
    half = dim // 2  # moitié des dimensions pour sin, moitié pour cos
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)  # fréquences géométriques
    args = t.float()[:, None] * freqs[None]  # produit pas de temps × fréquences, forme (B, half)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)  # concaténation sinus et cosinus
    if dim % 2:  # dimension impaire
        emb = F.pad(emb, (0, 1))  # ajout d'une colonne de zéros pour atteindre dim
    return emb  # vecteur qui représente chaque pas de temps


class ConditionEmbedding(nn.Module):
    """Combine le pas de temps et la classe en un seul vecteur de conditionnement.

    L'indice num_classes est réservé à la classe « vide » : pendant l'entraînement,
    une partie des étiquettes y est remplacée, ce qui permet la guidance sans classifieur.
    """

    def __init__(self, base_ch, emb_dim, num_classes):
        """Crée le petit réseau du temps et la table d'embeddings des classes."""
        super().__init__()  # initialisation de nn.Module
        self.base_ch = base_ch  # taille de l'encodage sinusoïdal du temps
        self.null_class = num_classes  # indice de la classe « vide »
        self.time_mlp = nn.Sequential(  # petit réseau qui transforme l'encodage du temps
            # couche linéaire, activation SiLU, couche linéaire
            nn.Linear(base_ch, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim),
        )
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)  # un vecteur appris par classe (+ classe vide)

    def forward(self, t, y=None):
        """Renvoie le vecteur de conditionnement (temps + classe) de chaque image."""
        emb = self.time_mlp(timestep_embedding(t, self.base_ch))  # vecteur du pas de temps
        if y is None:  # aucune classe fournie
            y = torch.full_like(t, self.null_class)  # utilisation de la classe vide
        return emb + self.class_emb(y)  # somme des informations de temps et de classe


def _norm(ch):
    """Normalisation par groupes (au plus 8 groupes) pour `ch` canaux."""
    return nn.GroupNorm(min(8, ch), ch)  # stabilise l'apprentissage, indépendamment de la taille du lot


class ResBlock(nn.Module):
    """Bloc résiduel : deux convolutions, le conditionnement est ajouté entre les deux."""

    def __init__(self, in_ch, out_ch, emb_dim, dropout=0.1):
        """Crée les couches du bloc résiduel."""
        super().__init__()  # initialisation de nn.Module
        self.norm1 = _norm(in_ch)  # normalisation avant la première convolution
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)  # première convolution 3x3
        self.emb_proj = nn.Linear(emb_dim, out_ch)  # projette le conditionnement sur le nombre de canaux
        self.norm2 = _norm(out_ch)  # normalisation avant la seconde convolution
        self.dropout = nn.Dropout(dropout)  # dropout pour limiter le surapprentissage
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)  # seconde convolution 3x3
        # Connexion résiduelle : convolution 1x1 si le nombre de canaux change, sinon identité.
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        """Applique le bloc à x en tenant compte du conditionnement emb."""
        h = self.conv1(F.silu(self.norm1(x)))  # normalisation, activation SiLU, convolution
        h = h + self.emb_proj(F.silu(emb))[:, :, None, None]  # ajout du conditionnement sur chaque pixel
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))  # normalisation, activation, dropout, convolution
        return h + self.skip(x)  # sortie = transformation + entrée (connexion résiduelle)


class AttentionBlock(nn.Module):
    """Auto-attention sur les positions de la carte de caractéristiques."""

    def __init__(self, ch, heads=4):
        """Crée la normalisation et l'attention multi-têtes."""
        super().__init__()  # initialisation de nn.Module
        self.norm = _norm(ch)  # normalisation avant l'attention
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)  # attention à `heads` têtes

    def forward(self, x):
        """Chaque pixel regarde tous les autres pour capter des liens à longue distance."""
        b, c, h, w = x.shape  # dimensions du lot
        seq = self.norm(x).flatten(2).transpose(1, 2)  # image vue comme une suite de pixels (B, H*W, C)
        out, _ = self.attn(seq, seq, seq, need_weights=False)  # auto-attention (requêtes = clés = valeurs)
        return x + out.transpose(1, 2).reshape(b, c, h, w)  # retour à la forme image + connexion résiduelle


class Downsample(nn.Module):
    """Divise la résolution par 2."""

    def __init__(self, ch):
        """Crée la convolution de pas 2."""
        super().__init__()  # initialisation de nn.Module
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)  # convolution de pas 2 : hauteur et largeur / 2

    def forward(self, x):
        """Réduit la taille de l'image."""
        return self.conv(x)  # application de la convolution


class Upsample(nn.Module):
    """Multiplie la résolution par 2."""

    def __init__(self, ch):
        """Crée la convolution appliquée après l'agrandissement."""
        super().__init__()  # initialisation de nn.Module
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)  # convolution 3x3 qui lisse l'image agrandie

    def forward(self, x):
        """Agrandit l'image puis la lisse."""
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))  # agrandissement ×2 puis convolution


class UNet(nn.Module):
    """U-Net compact : prédit le bruit eps à partir de (x_t, t, y).

    Avec les réglages par défaut, une image 28x28 passe par les résolutions
    28 -> 14 -> 7 (et 32 -> 16 -> 8 pour CIFAR-10), avec de l'attention à 7x7.
    """

    def __init__(self, in_channels=1, base_ch=64, ch_mults=(1, 2, 2), num_res_blocks=2,
                 attn_levels=(2,), num_classes=10, dropout=0.1):
        """Construit les chemins descendant, central et montant du U-Net."""
        super().__init__()  # initialisation de nn.Module
        emb_dim = base_ch * 4  # taille du vecteur de conditionnement
        self.num_classes = num_classes  # nombre de classes réelles (la classe vide a cet indice)
        self.cond = ConditionEmbedding(base_ch, emb_dim, num_classes)  # module de conditionnement
        self.conv_in = nn.Conv2d(in_channels, base_ch, 3, padding=1)  # 1re convolution : image -> base_ch canaux

        # Chemin descendant : on garde la taille de chaque sortie pour les connexions de saut.
        self.down = nn.ModuleList()  # liste des blocs du chemin descendant
        skips = [base_ch]  # nombres de canaux des sorties mises de côté
        ch = base_ch  # nombre de canaux courant
        for level, mult in enumerate(ch_mults):  # un niveau par résolution
            out = base_ch * mult  # nombre de canaux à ce niveau
            for _ in range(num_res_blocks):  # plusieurs blocs résiduels par niveau
                self.down.append(ResBlock(ch, out, emb_dim, dropout))  # ajout d'un bloc résiduel
                ch = out  # mise à jour du nombre de canaux
                if level in attn_levels:  # niveau avec attention
                    self.down.append(AttentionBlock(ch))  # ajout d'un bloc d'attention
                skips.append(ch)  # cette sortie servira de connexion de saut
            if level < len(ch_mults) - 1:  # tous les niveaux sauf le dernier
                self.down.append(Downsample(ch))  # réduction de la résolution
                skips.append(ch)  # la sortie réduite sert aussi de connexion de saut

        self.mid = nn.ModuleList([  # partie centrale, à la plus basse résolution
            # bloc résiduel, attention, bloc résiduel
            ResBlock(ch, ch, emb_dim, dropout), AttentionBlock(ch), ResBlock(ch, ch, emb_dim, dropout),
        ])

        # Chemin montant : chaque bloc résiduel reçoit une connexion de saut concaténée.
        self.up = nn.ModuleList()  # liste des blocs du chemin montant
        for level, mult in reversed(list(enumerate(ch_mults))):  # niveaux parcourus en sens inverse
            out = base_ch * mult  # nombre de canaux à ce niveau
            for _ in range(num_res_blocks + 1):  # un bloc de plus qu'à la descente
                # entrée du bloc = canaux courants + canaux de la connexion de saut
                self.up.append(ResBlock(ch + skips.pop(), out, emb_dim, dropout))
                ch = out  # mise à jour du nombre de canaux
                if level in attn_levels:  # niveau avec attention
                    self.up.append(AttentionBlock(ch))  # ajout d'un bloc d'attention
            if level > 0:  # tous les niveaux sauf le plus haut
                self.up.append(Upsample(ch))  # augmentation de la résolution

        # Tête de sortie : normalisation, activation, convolution vers le nombre de canaux de l'image.
        self.out = nn.Sequential(_norm(ch), nn.SiLU(), nn.Conv2d(ch, in_channels, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)  # poids à zéro : le modèle prédit un bruit nul au départ
        nn.init.zeros_(self.out[-1].bias)  # biais à zéro également

    @staticmethod
    def _run_block(block, h, emb):
        """Applique un bloc ; seuls les blocs résiduels reçoivent le conditionnement."""
        return block(h, emb) if isinstance(block, ResBlock) else block(h)  # appel adapté au type de bloc

    def forward(self, x, t, y=None):
        """x : (B, C, H, W) bruitée, t : (B,) pas de temps, y : (B,) classes ou None (classe vide)."""
        emb = self.cond(t, y)  # vecteur de conditionnement temps + classe
        h = self.conv_in(x)  # première convolution
        hs = [h]  # pile des sorties gardées pour les connexions de saut
        for block in self.down:  # chemin descendant
            h = self._run_block(block, h, emb)  # application du bloc
            if not isinstance(block, AttentionBlock):  # bloc résiduel ou réduction
                hs.append(h)  # nouvelle sortie mise de côté
            else:  # bloc d'attention
                hs[-1] = h  # remplace la dernière sortie (même nombre d'éléments que `skips`)
        for block in self.mid:  # partie centrale
            h = self._run_block(block, h, emb)  # application du bloc
        for block in self.up:  # chemin montant
            if isinstance(block, ResBlock):  # les blocs résiduels reçoivent une connexion de saut
                h = torch.cat([h, hs.pop()], dim=1)  # concaténation selon les canaux
            h = self._run_block(block, h, emb)  # application du bloc
        return self.out(h)  # bruit prédit, même forme que l'image d'entrée


def count_parameters(model):
    """Nombre de paramètres entraînables du modèle."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)  # somme des tailles des tenseurs
