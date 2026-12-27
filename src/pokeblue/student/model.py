"""Réseau de l'élève : écran (tuiles, personnages) + carte + vecteur d'état → bouton et valeur.

- tuiles : plongement de 8 dimensions par n° de tuile ; personnages et objets affichés :
  plongement de 8 dimensions par image et 4 orientations, étalés sur leurs 2 × 2 tuiles ;
  puis 3 convolutions sur la grille 18 × 20 (texte, menus, décor, PNJ) ;
- identifiants (espèces, attaques, dresseur, tileset, lieu de retour) : plongements ;
- carte : plongement de 16 dimensions ;
- vecteur d'état : couche dense.
Tronc commun de 512 puis 256, têtes politique (N_ACTIONS) et valeur (pour le
renforcement qui suivra l'imitation). Environ 1,4 M de paramètres.

Un modèle d'avant `obs.FULL` (`vec_size` ≤ V2_SIZE) ne lit que le début de l'écran et du
vecteur : les anciens modèles jouent sans changement, et servent de témoins.
"""

from __future__ import annotations

import torch as th
from torch import nn

from pokeblue.state import ram_symbols as sym
from pokeblue.student.obs import (
    CELLS,
    COLS,
    N_ACTIONS,
    N_IDS,
    N_MOVE_IDS,
    N_SPECIES_IDS,
    ROWS,
    TILES,
    V2_SIZE,
    VEC_SIZE,
)

SPRITE_DIM, FACINGS, SPECIES_DIM, MOVE_DIM, SMALL_DIM, IDS_OUT = 8, 4, 16, 8, 8, 128

H, W = sym.SCREEN_HEIGHT, sym.SCREEN_WIDTH


def vec_size_of(state_dict: dict) -> int:
    """Taille du vecteur d'état attendue par un modèle sauvegardé (avec ou sans mémoire)."""
    return state_dict["state.0.weight"].shape[1]


class StudentNet(nn.Module):
    def __init__(self, tile_dim: int = 8, map_dim: int = 16, hidden: int = 512,
                 vec_size: int = VEC_SIZE) -> None:
        super().__init__()
        self.full = vec_size > V2_SIZE
        channels = tile_dim
        self.tile_emb = nn.Embedding(256, tile_dim)
        if self.full:
            channels += SPRITE_DIM + FACINGS
            self.sprite_emb = nn.Embedding(256, SPRITE_DIM, padding_idx=0)
            self.species_emb = nn.Embedding(256, SPECIES_DIM, padding_idx=0)
            self.move_emb = nn.Embedding(256, MOVE_DIM, padding_idx=0)
            self.trainer_emb = nn.Embedding(256, SMALL_DIM, padding_idx=0)
            self.tileset_emb = nn.Embedding(256, SMALL_DIM)
            self.ids = nn.Sequential(
                nn.Linear(N_SPECIES_IDS * SPECIES_DIM + N_MOVE_IDS * MOVE_DIM + 2 * SMALL_DIM + map_dim,
                          IDS_OUT), nn.ReLU())
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            conv_out = self.conv(th.zeros(1, channels, H, W)).shape[1]
        self.screen = nn.Sequential(nn.Linear(conv_out, 256), nn.ReLU())
        self.map_emb = nn.Embedding(256, map_dim)
        self.vec_size = vec_size
        self.state = nn.Sequential(nn.Linear(vec_size, 256), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(256 + map_dim + 256 + IDS_OUT * self.full, hidden), nn.ReLU(),
                                   nn.Linear(hidden, 256), nn.ReLU())
        self.policy = nn.Linear(256, N_ACTIONS)
        self.value = nn.Linear(256, 1)

    def forward(self, tiles: th.Tensor, maps: th.Tensor, vecs: th.Tensor):
        tiles = tiles.long()
        x = self.tile_emb(tiles[:, :TILES]).view(-1, H, W, self.tile_emb.embedding_dim)
        if self.full:
            x = th.cat([x, self._sprites(tiles)], dim=3)
        screen = self.screen(self.conv(x.permute(0, 3, 1, 2)))
        parts = [screen, self.map_emb(maps.long()), self.state(vecs[:, :self.vec_size].float())]
        if self.full:
            parts.append(self._ids(tiles[:, -N_IDS:]))
        z = th.cat(parts, dim=1)
        h = self.trunk(z)
        return self.policy(h), self.value(h).squeeze(-1)

    def _sprites(self, tiles: th.Tensor) -> th.Tensor:
        """Grilles des personnages (9 × 10 cases), étalées sur les 18 × 20 tuiles."""
        pictures = tiles[:, TILES:TILES + CELLS]
        facings = tiles[:, TILES + CELLS:TILES + 2 * CELLS]
        grid = th.cat([self.sprite_emb(pictures),
                       nn.functional.one_hot(facings, FACINGS + 1)[..., 1:].float()], dim=2)
        grid = grid.view(-1, ROWS, COLS, SPRITE_DIM + FACINGS)
        return grid.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)

    def _ids(self, ids: th.Tensor) -> th.Tensor:
        moves = N_SPECIES_IDS + N_MOVE_IDS
        return self.ids(th.cat([
            self.species_emb(ids[:, :N_SPECIES_IDS]).flatten(1),
            self.move_emb(ids[:, N_SPECIES_IDS:moves]).flatten(1),
            self.trainer_emb(ids[:, moves]), self.tileset_emb(ids[:, moves + 1]),
            self.map_emb(ids[:, moves + 2])], dim=1))
