"""Observation de l'élève : uniquement l'état du jeu, lu en RAM ou à l'écran.

- `tiles` : les 360 tuiles de l'écran (20 × 18), soit le décor, le texte et les menus ;
- `map`   : n° de la carte ;
- `vec`   : position, orientation, mode détecté, équipe, badges, argent, objets
            utiles, drapeaux d'événements nommés par pokered, action précédente, et en
            combat ce qu'un joueur voit (PV, types, attaques, efficacité, PP : les
            163 valeurs de pokeblue.rl.features ; zéros hors combat).

Rien ne vient du script (pas d'objectif, pas de chemin) : l'élève doit déduire où
aller de ce qu'il voit et de sa progression (drapeaux).
"""

from __future__ import annotations

import numpy as np

from pokeblue.knowledge.gen1_data import EVENTS, ITEM_IDS
from pokeblue.rl.features import OBS_SIZE as BATTLE_SIZE
from pokeblue.rl.features import encode as battle_features
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import GameState
from pokeblue.state.mode_detector import Mode, detect_mode

BUTTONS = ("up", "down", "left", "right", "a", "b", "start", "select")
NOOP = len(BUTTONS)                       # laisser le jeu avancer sans rien presser
N_ACTIONS = len(BUTTONS) + 1
ACTION_INDEX = {b: i for i, b in enumerate(BUTTONS)}
EVENT_INDEX = {flag: i for i, flag in enumerate(sorted(EVENTS))}
MODES = list(Mode)
TRACKED_ITEMS = ("POTION", "SUPER_POTION", "HYPER_POTION", "POKE_BALL", "OAKS_PARCEL",
                 "POKEDEX", "TOWN_MAP", "HM_CUT", "S_S_TICKET", "BICYCLE")
COORD_SCALE = 64.0

VEC_SIZE = (2 + 4 + len(MODES) + 2 + 3 + 6 * 4 + 8 + 1 + len(TRACKED_ITEMS)
            + len(EVENT_INDEX) + N_ACTIONS + BATTLE_SIZE)
TILES = sym.SCREEN_AREA


def action_of(button: str | None) -> int:
    return NOOP if button is None else ACTION_INDEX[button]


def encode(state: GameState, prev_action: int = NOOP) -> tuple[np.ndarray, int, np.ndarray]:
    """(tuiles uint8 [360], carte, vecteur float32 [VEC_SIZE])."""
    tiles = np.frombuffer(state.tilemap, dtype=np.uint8).copy()
    vec = np.zeros(VEC_SIZE, dtype=np.float32)
    k = 0
    vec[k], vec[k + 1] = state.x / COORD_SCALE, state.y / COORD_SCALE
    k += 2
    facing = {sym.SPRITE_FACING_DOWN: 0, sym.SPRITE_FACING_UP: 1,
              sym.SPRITE_FACING_LEFT: 2, sym.SPRITE_FACING_RIGHT: 3}.get(state.facing)
    if facing is not None:
        vec[k + facing] = 1.0
    k += 4
    vec[k + MODES.index(detect_mode(state))] = 1.0
    k += len(MODES)
    vec[k], vec[k + 1] = float(state.scripted), float(state.battle is not None)
    k += 2
    vec[k + min(state.walk_bike_surf, 2)] = 1.0
    k += 3
    for i, mon in enumerate(state.party[:6]):
        vec[k + 4 * i:k + 4 * i + 4] = (1.0, mon.hp_fraction, mon.level / 100, float(mon.status != 0))
    k += 24
    for b in range(8):
        vec[k + b] = float(state.badges >> b & 1)
    k += 8
    vec[k] = min(state.money / 10_000, 1.0)
    k += 1
    for i, item in enumerate(TRACKED_ITEMS):
        vec[k + i] = min(state.item_count(ITEM_IDS[item]), 10) / 10
    k += len(TRACKED_ITEMS)
    flags = state.event_flags
    for flag, i in EVENT_INDEX.items():
        if flags >> flag & 1:
            vec[k + i] = 1.0
    k += len(EVENT_INDEX)
    vec[k + prev_action] = 1.0
    k += N_ACTIONS
    if state.battle is not None:
        vec[k:k + BATTLE_SIZE] = np.clip(battle_features(state), 0.0, 1.0)
    return tiles, state.map_id, vec
