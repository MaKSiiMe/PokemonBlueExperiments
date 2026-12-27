"""Observation de l'élève : uniquement l'état du jeu, lu en RAM ou à l'écran.

- `tiles` : les 360 tuiles de l'écran (20 × 18), soit le décor, le texte et les menus ;
- `map`   : n° de la carte ;
- `vec`   : position, orientation, mode détecté, équipe, badges, argent, objets
            utiles, drapeaux d'événements nommés par pokered, action précédente, et en
            combat ce qu'un joueur voit (PV, types, attaques, efficacité, PP : les
            163 valeurs de pokeblue.rl.features ; zéros hors combat).

            Puis les `EXTRAS`, ce qu'un joueur lit dans ses menus : argent, niveau, PV et
            quantités en paliers, PP et puissance des attaques, CS connues, sac entier.
            Une seule valeur continue ne suffit pas : à 1 465 ¥, l'élève hésitait entre
            acheter (à partir de 1 500 ¥) et s'entraîner, et oscillait sans fin.

            Enfin `FULL` (26/12) : tout ce que le jeu montre encore et qui manquait, dont
            les personnages voisins, les objets ramassés et les baisses de stats.
            Seule mémoire : les poubelles de Carmin déjà fouillées (`remembered`), et
            celles qui restent possibles, placées à l'écran (`cans_around`).

`tiles` est suivi de deux grilles de 9 × 10 cases, les personnages et objets affichés
(image, orientation), puis d'identifiants (espèces, attaques, dresseur…) : voir `screen`.
Sans eux, l'élève poussait sans fin un PNJ invisible pour lui (Océane : les 6 parties bloquées rejouées).

Rien ne vient du script (pas d'objectif, pas de chemin) : l'élève doit déduire où
aller de ce qu'il voit et de sa progression (drapeaux).
"""

from __future__ import annotations

import numpy as np

from pokeblue.emulator.core import LONG
from pokeblue.knowledge.gen1_data import (
    EVENTS,
    ITEM_IDS,
    ITEMS,
    MOVE_IDS,
    MOVES,
    SPECIES_IDS,
    TOGGLE_NAMES,
)
from pokeblue.knowledge.puzzles import puzzle
from pokeblue.rl.features import OBS_SIZE as BATTLE_SIZE
from pokeblue.rl.features import STAT_SCALE, STATUS_BITS
from pokeblue.rl.features import encode as battle_features
from pokeblue.skills.puzzles import TrashCanMemory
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

HM_MOVES = ("CUT", "FLY", "SURF", "STRENGTH", "FLASH")
COUNTED_ITEMS = ("POTION", "SUPER_POTION", "HYPER_POTION", "MAX_POTION", "FULL_RESTORE",
                 "REVIVE", "POKE_BALL", "GREAT_BALL")
ITEM_INDEX = {item: i for i, item in enumerate(sorted(ITEMS))}
MONEY_STEPS = np.array([*range(100, 3_001, 100), *range(3_500, 10_001, 500),
                        *range(20_000, 100_001, 10_000)])
LEVELS, HP_STEPS, COUNTS, MOVE_VALUES = 101, 20, 10, 5
EXTRAS = (LEVELS + HP_STEPS + 4 * MOVE_VALUES + len(HM_MOVES) + len(MONEY_STEPS)
          + COUNTS * (len(COUNTED_ITEMS) + 1) + len(ITEM_INDEX))
# Taille avant les EXTRAS : les modèles d'avant le 21/12 au soir lisent ce début de vecteur.
CORE_SIZE = (2 + 4 + len(MODES) + 2 + 3 + 6 * 4 + 8 + 1 + len(TRACKED_ITEMS)
            + len(EVENT_INDEX) + N_ACTIONS + BATTLE_SIZE)
V2_SIZE = CORE_SIZE + EXTRAS              # avec les EXTRAS, avant `FULL` (26/12)
TILES = sym.SCREEN_AREA

# Une case = 2 × 2 tuiles ; le joueur occupe toujours la case (4, 4) de l'écran.
ROWS, COLS = sym.SCREEN_HEIGHT // 2, sym.SCREEN_WIDTH // 2
PLAYER_ROW, PLAYER_COL = 4, 4
CELLS = ROWS * COLS
PARTY, SLOTS = 6, 4
N_SPECIES_IDS, N_MOVE_IDS = PARTY + 1, PARTY * SLOTS          # équipe, puis adversaire
N_IDS = N_SPECIES_IDS + N_MOVE_IDS + 3                        # + dresseur, tileset, retour après K.O.
SCREEN_SIZE = TILES + 2 * CELLS + N_IDS

NEIGHBOURS = ((0, -1), (0, 1), (-1, 0), (1, 0))               # haut, bas, gauche, droite
STARTERS = tuple(SPECIES_IDS[s] for s in ("BULBASAUR", "CHARMANDER", "SQUIRTLE"))
STAT_MODS, VOLATILE_BITS, TOWN_BITS, DEX_STEPS = 6, 24, 16, 15
PARTY_DETAIL = 5 + SLOTS + 1 + len(STATUS_BITS)               # stats, PP, statut
FULL = (len(NEIGHBOURS) + len(TOGGLE_NAMES) + 2 * 8 + PARTY * PARTY_DETAIL
        + 2 * STAT_MODS + 1 + 2 * VOLATILE_BITS
        + 2 + 2 + TOWN_BITS + 1 + 2 + DEX_STEPS + 1 + 2 * len(STARTERS))
FULL_SIZE = V2_SIZE + FULL                # avec `FULL`, avant la mémoire des poubelles
CANS = len(puzzle("vermilion_trash_cans")["cans"])
MEMORY = 2 * CANS + 1                     # écartées, 1er interrupteur, « indice pair »
MEMORY_SIZE = FULL_SIZE + MEMORY          # avec la mémoire, avant sa grille (26/12 au soir)
VEC_SIZE = MEMORY_SIZE + CELLS


def action_of(button: str | None) -> int:
    return NOOP if button is None else ACTION_INDEX[button.removesuffix(LONG)]


def extras(state: GameState) -> np.ndarray:
    """Paliers (1 jusqu'à la valeur, 0 ensuite) et contenu des menus."""
    out = np.zeros(EXTRAS, dtype=np.float32)
    k = 0
    lead = next((mon for mon in state.party if mon.hp > 0), None)
    if lead is not None:
        out[k + min(lead.level, LEVELS - 1)] = 1.0
        out[k + LEVELS:k + LEVELS + int(np.ceil(lead.hp_fraction * HP_STEPS))] = 1.0
        for i, (move_id, pp) in enumerate(zip(lead.moves, lead.pp, strict=True)):
            if move_id in MOVES:
                move = MOVES[move_id]
                j = k + LEVELS + HP_STEPS + i * MOVE_VALUES
                out[j:j + MOVE_VALUES] = (1.0, min(pp / max(move.pp, 1), 1.0), float(pp == 0),
                                          float(move.power > 0), min(move.power / 170, 1.0))
    k += LEVELS + HP_STEPS + 4 * MOVE_VALUES
    known = {m for mon in state.party for m in mon.moves}
    for i, name in enumerate(HM_MOVES):
        out[k + i] = float(MOVE_IDS[name] in known)
    k += len(HM_MOVES)
    out[k:k + len(MONEY_STEPS)] = state.money >= MONEY_STEPS
    k += len(MONEY_STEPS)
    counts = [state.item_count(ITEM_IDS[name]) for name in COUNTED_ITEMS]
    for n in (*counts, sum(counts[:5])):                    # le dernier : tous les soins
        out[k:k + min(n, COUNTS)] = 1.0
        k += COUNTS
    for item, _ in state.bag:
        if item in ITEM_INDEX:
            out[k + ITEM_INDEX[item]] = 1.0
    return out


def screen(state: GameState) -> np.ndarray:
    """uint8 [SCREEN_SIZE] : tuiles du fond, images des sprites par case, orientations
    (1 à 4, 0 sans sprite), puis identifiants (0 = absent)."""
    out = np.zeros(SCREEN_SIZE, dtype=np.uint8)
    out[:TILES] = np.frombuffer(state.tilemap, dtype=np.uint8)
    if state.battle is None:
        for sprite in state.visible_sprites:
            row, col = sprite.y - state.y + PLAYER_ROW, sprite.x - state.x + PLAYER_COL
            if 0 <= row < ROWS and 0 <= col < COLS:
                cell = TILES + row * COLS + col
                out[cell], out[cell + CELLS] = sprite.picture, sprite.facing // 4 % 4 + 1
    k = TILES + 2 * CELLS
    for i, mon in enumerate(state.party[:PARTY]):
        out[k + i] = mon.species
        out[k + N_SPECIES_IDS + SLOTS * i:k + N_SPECIES_IDS + SLOTS * (i + 1)] = mon.moves
    if state.battle is not None:
        out[k + PARTY] = state.battle.enemy.species
        if state.battle.is_trainer:
            out[k + N_IDS - 3] = state.battle.trainer_class
    out[k + N_IDS - 2], out[k + N_IDS - 1] = state.tileset, state.last_blackout_map
    return out


def _bits(value: int, n: int) -> list[float]:
    return [float(value >> i & 1) for i in range(n)]


def full(state: GameState) -> np.ndarray:
    """Ce que le jeu montre et que les blocs précédents taisent. Valeurs dans [0, 1]."""
    around = {(s.x - state.x, s.y - state.y) for s in state.visible_sprites}
    out = [float(state.battle is None and d in around) for d in NEIGHBOURS]
    out += _bits(state.hidden_objects, len(TOGGLE_NAMES))
    out += _bits(state.status_flags1, 8) + _bits(state.status_flags4, 8)
    for i in range(PARTY):
        if i >= len(state.party):
            out += [0.0] * PARTY_DETAIL
            continue
        mon = state.party[i]
        out += [min(v / STAT_SCALE, 1.0)
                for v in (mon.max_hp, mon.attack, mon.defense, mon.speed, mon.special)]
        out += [min(pp / max(MOVES[m].pp, 1), 1.0) if m in MOVES else 0.0
                for m, pp in zip(mon.moves, mon.pp, strict=True)]
        out += [float(mon.status & sym.SLP_MASK > 0), *(float(mon.status >> b & 1) for b in STATUS_BITS)]
    battle = state.battle
    if battle is None:
        out += [0.0] * (2 * STAT_MODS + 1 + 2 * VOLATILE_BITS)
    else:                                # les baisses : ramenées à 0 par le bloc de combat
        out += [min(max((7 - m) / 6, 0.0), 1.0) for mon in (battle.player, battle.enemy)
                for m in mon.stat_mods]
        out.append(min(max((battle.enemy.level - battle.player.level) / 20, 0.0), 1.0))
        out += _bits(battle.player_volatile, VOLATILE_BITS) + _bits(battle.enemy_volatile, VOLATILE_BITS)
    owned = state.pokedex_owned.bit_count()
    out += [float(state.repel_steps > 0), min(state.repel_steps / 250, 1.0),
            min(state.safari_steps / 502, 1.0), min(state.safari_balls / 30, 1.0)]
    out += _bits(state.towns_visited, TOWN_BITS)
    out += [min(state.box_count / 20, 1.0), owned / 151, state.pokedex_seen.bit_count() / 151]
    out += [float(owned >= 10 * (i + 1)) for i in range(DEX_STEPS)]
    out.append(float(state.map_pal_offset > 0))               # grotte sans Flash
    out += [float(chosen == s) for chosen in (state.player_starter, state.rival_starter) for s in STARTERS]
    return np.asarray(out, dtype=np.float32)


def remembered(memory: TrashCanMemory) -> np.ndarray:
    """Poubelles de Carmin déjà fouillées : sans elles, l'élève refaisait les deux mêmes."""
    out = np.zeros(MEMORY, dtype=np.float32)
    out[list(memory.tried)] = 1.0
    if memory.first is not None:
        out[CANS + memory.first] = 1.0
    out[-1] = float(memory.even)
    return out


def cans_around(state: GameState, memory: TrashCanMemory) -> np.ndarray:
    """Les poubelles encore possibles, à leur place à l'écran (une valeur par case). Par
    numéro seulement, l'élève refouillait la poubelle qu'il avait devant lui."""
    out = np.zeros(CELLS, dtype=np.float32)
    if state.map_id == memory.map_id and state.battle is None:
        for can in memory.options():
            x, y = memory.data["cans"][can]
            row, col = y - state.y + PLAYER_ROW, x - state.x + PLAYER_COL
            if 0 <= row < ROWS and 0 <= col < COLS:
                out[row * COLS + col] = 1.0
    return out


def encode(state: GameState, prev_action: int = NOOP,
           memory: TrashCanMemory | None = None) -> tuple[np.ndarray, int, np.ndarray]:
    """(écran uint8 [SCREEN_SIZE], carte, vecteur float32 [VEC_SIZE]). `memory` est mise à
    jour avec cet état : la même doit servir à chaque pas de la partie."""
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
    vec[CORE_SIZE:V2_SIZE] = extras(state)
    vec[V2_SIZE:FULL_SIZE] = full(state)
    if memory is not None:
        memory.update(state)
        vec[FULL_SIZE:MEMORY_SIZE] = remembered(memory)
        vec[MEMORY_SIZE:] = cans_around(state, memory)
    return screen(state), state.map_id, vec
