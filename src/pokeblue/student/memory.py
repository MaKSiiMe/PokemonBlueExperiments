"""Mémoire courte de l'élève : de quoi sortir des boucles d'un imitateur.

Sans mémoire, l'élève peut osciller entre deux cases (Argenta, haut/bas pendant
4 400 actions) ou pousser contre un mur (Mont Sélénite, droite pendant 4 900 actions) :
deux situations identiques à ses yeux appellent le même bouton. On lui donne sa propre
histoire récente, jamais une information du script :
- depuis combien d'actions sa position (carte, x, y) n'a pas changé ;
- combien de fois il est passé sur la case courante dans les `WINDOW` dernières actions ;
- ses `LAST_ACTIONS` dernières actions (au-delà de la précédente, déjà dans `vec`).

Tout se recalcule à partir de la suite des observations (carte, position, action
précédente), donc à partir des enregistrements existants, sans rejouer de parties.
"""

from __future__ import annotations

from collections import Counter, deque

import numpy as np

from pokeblue.rl.features import OBS_SIZE as BATTLE_SIZE
from pokeblue.student.obs import COORD_SCALE, N_ACTIONS, NOOP, VEC_SIZE

WINDOW = 200
LAST_ACTIONS = 3                      # actions t-2, t-3, t-4
MEMORY_SIZE = 2 + LAST_ACTIONS * N_ACTIONS
STILL_CAP = 100
VISIT_CAP = 50
# Position et action précédente dans `vec` (obs.encode) : x, y en tête, l'action
# précédente juste avant les valeurs de combat.
_PREV_START = VEC_SIZE - N_ACTIONS - BATTLE_SIZE


class Memory:
    def __init__(self) -> None:
        self.still = 0
        self.last: tuple | None = None
        self.window: deque = deque()
        self.visits: Counter = Counter()
        self.actions: deque = deque([NOOP] * (LAST_ACTIONS + 1), maxlen=LAST_ACTIONS + 1)

    def update(self, map_id: int, x: int, y: int, prev_action: int) -> np.ndarray:
        """Mémoire après l'observation courante (à appeler une fois par action)."""
        pos = (map_id, x, y)
        self.still = self.still + 1 if pos == self.last else 0
        self.last = pos
        self.window.append(pos)
        self.visits[pos] += 1
        if len(self.window) > WINDOW:
            old = self.window.popleft()
            self.visits[old] -= 1
        self.actions.append(prev_action)
        feats = np.zeros(MEMORY_SIZE, dtype=np.float32)
        feats[0] = min(self.still, STILL_CAP) / STILL_CAP
        feats[1] = min(self.visits[pos], VISIT_CAP) / VISIT_CAP
        older = list(self.actions)[:LAST_ACTIONS]          # t-4 … t-2
        for k, action in enumerate(reversed(older)):
            feats[2 + k * N_ACTIONS + action] = 1.0
        return feats


def decode_position(vec: np.ndarray) -> tuple[int, int, int]:
    """(x, y, action précédente) relus dans un vecteur d'observation enregistré."""
    x = int(round(float(vec[0]) * COORD_SCALE))
    y = int(round(float(vec[1]) * COORD_SCALE))
    prev = int(np.argmax(vec[_PREV_START:_PREV_START + N_ACTIONS]))
    return x, y, prev


def memory_for_episode(maps: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    """Mémoire de chaque pas d'une partie enregistrée (dans l'ordre)."""
    mem = Memory()
    out = np.zeros((len(maps), MEMORY_SIZE), dtype=np.float32)
    for i in range(len(maps)):
        x, y, prev = decode_position(vecs[i])
        out[i] = mem.update(int(maps[i]), x, y, prev)
    return out
