"""Réseau de l'élève : écran (tuiles) + carte + vecteur d'état → bouton et valeur.

- tuiles : plongement de 8 dimensions par n° de tuile, puis 3 convolutions sur la
  grille 18 × 20 (texte, menus, décor) ;
- carte : plongement de 16 dimensions ;
- vecteur d'état : couche dense.
Tronc commun de 512 puis 256, têtes politique (N_ACTIONS) et valeur (pour le
renforcement qui suivra l'imitation). Environ 1 M de paramètres.
"""

from __future__ import annotations

import torch as th
from torch import nn

from pokeblue.state import ram_symbols as sym
from pokeblue.student.obs import N_ACTIONS, VEC_SIZE

H, W = sym.SCREEN_HEIGHT, sym.SCREEN_WIDTH


def vec_size_of(state_dict: dict) -> int:
    """Taille du vecteur d'état attendue par un modèle sauvegardé (avec ou sans mémoire)."""
    return state_dict["state.0.weight"].shape[1]


class StudentNet(nn.Module):
    def __init__(self, tile_dim: int = 8, map_dim: int = 16, hidden: int = 512,
                 vec_size: int = VEC_SIZE) -> None:
        super().__init__()
        self.tile_emb = nn.Embedding(256, tile_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(tile_dim, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            conv_out = self.conv(th.zeros(1, tile_dim, H, W)).shape[1]
        self.screen = nn.Sequential(nn.Linear(conv_out, 256), nn.ReLU())
        self.map_emb = nn.Embedding(256, map_dim)
        self.vec_size = vec_size
        self.state = nn.Sequential(nn.Linear(vec_size, 256), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(256 + map_dim + 256, hidden), nn.ReLU(),
                                   nn.Linear(hidden, 256), nn.ReLU())
        self.policy = nn.Linear(256, N_ACTIONS)
        self.value = nn.Linear(256, 1)

    def forward(self, tiles: th.Tensor, maps: th.Tensor, vecs: th.Tensor):
        x = self.tile_emb(tiles.long()).view(-1, H, W, self.tile_emb.embedding_dim)
        screen = self.screen(self.conv(x.permute(0, 3, 1, 2)))
        z = th.cat([screen, self.map_emb(maps.long()), self.state(vecs.float())], dim=1)
        h = self.trunk(z)
        return self.policy(h), self.value(h).squeeze(-1)
