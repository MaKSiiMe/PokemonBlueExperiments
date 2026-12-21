"""Observation d'un point de décision de combat : vecteur de taille fixe `OBS_SIZE`.

Uniquement ce qu'un joueur voit ou sait : son équipe (PV, attaques, PP), le Pokémon
adverse (espèce, niveau, PV, statut, types) et les tables Gen 1 de pokered. Les
attaques de l'adversaire, présentes en RAM, ne sont pas lues (même règle que
l'énigme des poubelles : jouer « en joueur informé », sans index cachés).

Toutes les valeurs sont ramenées vers [0, 1] (quelques-unes peuvent dépasser un peu).
"""

from __future__ import annotations

import numpy as np

from pokeblue.knowledge.gen1_data import (
    ITEM_IDS,
    MOVES,
    TYPE_NAMES,
    is_special_type,
    type_multiplier,
)
from pokeblue.skills.battle import HEALING_ITEMS, has_pp, move_score
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import BattleMon, GameState, PartyMon

TYPE_INDEX = {tid: i for i, tid in enumerate(sorted(TYPE_NAMES))}
N_TYPES = len(TYPE_INDEX)
STAT_SCALE = 400.0
MAX_POWER = max(m.power for m in MOVES.values())
STATUS_BITS = (sym.PSN, sym.BRN, sym.FRZ, sym.PAR)

MON_SIZE = 2 + 5 + N_TYPES + 4 + 6
MOVE_SIZE = 10
PARTY_SIZE = 8
CONTEXT_SIZE = 9
OBS_SIZE = 2 * MON_SIZE + 4 * MOVE_SIZE + 6 * PARTY_SIZE + CONTEXT_SIZE


def _status(status: int) -> list[float]:
    return [float(status & sym.SLP_MASK > 0), *(float(status >> b & 1) for b in STATUS_BITS)]


def _types(types: tuple[int, int]) -> list[float]:
    out = [0.0] * N_TYPES
    for t in set(types):
        if t in TYPE_INDEX:
            out[TYPE_INDEX[t]] = 1.0
    return out


def _battle_mon(mon: BattleMon) -> list[float]:
    return [
        mon.hp_fraction, mon.level / 100, *_status(mon.status), *_types(mon.types),
        *(min(v / STAT_SCALE, 2.0) for v in (mon.attack, mon.defense, mon.speed, mon.special)),
        *((m - 7) / 6 for m in mon.stat_mods),
    ]


def _moves(player: BattleMon, enemy: BattleMon, disabled: int) -> list[float]:
    scores = [move_score(m, player, enemy) if m else 0.0 for m in player.moves]
    top = max(scores) or 1.0
    out: list[float] = []
    for i, (move_id, pp) in enumerate(zip(player.moves, player.pp, strict=True)):
        if not move_id or move_id not in MOVES:
            out += [0.0] * MOVE_SIZE
            continue
        move = MOVES[move_id]
        out += [
            1.0, min(pp / max(move.pp, 1), 1.0), move.power / MAX_POWER, move.accuracy / 100,
            type_multiplier(move.type, enemy.types) / 4, float(move.type in player.types),
            float(is_special_type(move.type)), scores[i] / top, float(i == disabled), float(move.power == 0),
        ]
    return out


def _party_mon(mon: PartyMon | None, active: bool, enemy: BattleMon) -> list[float]:
    if mon is None:
        return [0.0] * PARTY_SIZE
    offense = max((type_multiplier(MOVES[m].type, enemy.types) for m in mon.moves
                   if m in MOVES and MOVES[m].power > 0), default=0.0)
    defense = max(type_multiplier(t, mon.types) for t in set(enemy.types))
    return [1.0, mon.hp_fraction, mon.level / 100, float(mon.fainted), float(active),
            float(mon.status != 0), offense / 4, defense / 4]


def encode(state: GameState, forced_switch: bool = False, flee_wild: bool = False) -> np.ndarray:
    """Vecteur d'observation ; nul hors combat. `flee_wild` : l'objectif demande de
    fuir les combats sauvages (StrategyConfig.flee_when_ready)."""
    battle = state.battle
    if battle is None:
        return np.zeros(OBS_SIZE, dtype=np.float32)
    player, enemy = battle.player, battle.enemy
    heal = sum(state.item_count(ITEM_IDS[i]) for i in HEALING_ITEMS)
    party = list(state.party[:6]) + [None] * (6 - min(len(state.party), 6))
    values = [
        *_battle_mon(player), *_battle_mon(enemy),
        *_moves(player, enemy, battle.player_disabled_slot),
        *(v for i, mon in enumerate(party)
          for v in _party_mon(mon, i == battle.player_party_index, enemy)),
        float(battle.is_wild), float(battle.is_trainer), battle.enemy_party_count / 6,
        min(heal, 10) / 10, float(forced_switch), float(player.speed > enemy.speed),
        float(not has_pp(state)), max(-1.0, min((player.level - enemy.level) / 20, 1.0)),
        float(flee_wild),
    ]
    obs = np.asarray(values, dtype=np.float32)
    assert obs.shape == (OBS_SIZE,), obs.shape
    return obs


# ── Attaques adverses révélées (option) ───────────────────────────────────────

REVEALED_SLOTS = 4
REVEALED_SIZE = REVEALED_SLOTS * 5


def _move_key(name: str) -> str:
    """Nom comparable entre constante pokered et texte affiché (DOUBLE_EDGE / DOUBLE-EDGE,
    PSYCHIC_M / PSYCHIC)."""
    return "".join(c for c in name.removesuffix("_M") if c.isalnum())


MOVE_BY_KEY = {_move_key(m.name): mid for mid, m in MOVES.items()}


class RevealedMoves:
    """Attaques que l'adversaire a utilisées sous nos yeux, par Pokémon adverse.

    Seule source : le texte affiché « Enemy <POKéMON> used <ATTAQUE>! » (jamais les
    attaques présentes en RAM, que le joueur ne voit pas) ; même règle de « joueur
    informé » que le reste de l'observation."""

    # Mimique et Métronome annoncent ensuite l'attaque copiée ou tirée au sort, qui n'est
    # pas dans le jeu d'attaques de l'adversaire : l'annonce suivante est ignorée.
    PROXY_MOVES = frozenset(MOVE_BY_KEY[k] for k in ("MIRRORMOVE", "METRONOME"))

    def __init__(self) -> None:
        self.seen: dict[tuple[int, int], list[int]] = {}
        self.last_text = ""
        self.skip_next = False

    def observe(self, state: GameState) -> None:
        battle = state.battle
        if battle is None:
            return
        from pokeblue.skills.menu_reader import screen_text
        from pokeblue.state.screen import Screen

        text = screen_text(Screen(state.tilemap))
        start = text.find("Enemy ")
        used = text.find("used ", start) if start >= 0 else -1   # « │used » : collé au cadre
        end = text.find("!", used) if used >= 0 else -1
        if end < 0:
            return
        announce = text[start:end]
        if announce == self.last_text:          # même message, image suivante
            return
        self.last_text = announce
        move = MOVE_BY_KEY.get(_move_key(text[used + 5:end]))
        if move is None:
            return
        if self.skip_next:
            self.skip_next = False
            return
        self.skip_next = move in self.PROXY_MOVES
        key = (battle.enemy.species, battle.enemy.level)
        moves = self.seen.setdefault(key, [])
        if move not in moves and len(moves) < REVEALED_SLOTS:
            moves.append(move)

    def features(self, state: GameState) -> list[float]:
        battle = state.battle
        out: list[float] = []
        moves = self.seen.get((battle.enemy.species, battle.enemy.level), []) if battle else []
        for i in range(REVEALED_SLOTS):
            if i >= len(moves):
                out += [0.0] * 5
                continue
            move = MOVES[moves[i]]
            out += [1.0, type_multiplier(move.type, battle.player.types) / 4, move.power / MAX_POWER,
                    float(move.type in battle.enemy.types), float(is_special_type(move.type))]
        return out


def encode_with_revealed(state: GameState, forced_switch: bool, flee_wild: bool,
                         revealed: RevealedMoves) -> np.ndarray:
    return np.concatenate([encode(state, forced_switch, flee_wild),
                           np.asarray(revealed.features(state), dtype=np.float32)])
