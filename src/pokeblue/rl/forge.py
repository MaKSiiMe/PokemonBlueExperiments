"""Forge de combats : n'importe quel dresseur de pokered contre une équipe choisie.

La baseline s'arrête au 4ᵉ badge : sans forge, les arènes 5 à 8 et la Ligue ne
peuvent être ni testées ni apprises. On part d'une sauvegarde dans l'overworld, on
écrit l'équipe du joueur en RAM, puis on déclenche le combat par le chemin normal du
moteur : la boucle de l'overworld lance `NewBattle` dès que `wCurOpponent` est non
nul (home/overworld.asm), avec la classe de dresseur + OPP_ID_OFFSET et le n° d'équipe
dans `wTrainerNo` (constants/trainer_constants.asm). L'adversaire est donc
exactement celui du jeu (équipe, IA, objets) ; seule l'équipe du joueur est
construite.

Formules reprises de pokered et vérifiées sur les Pokémon réels des sauvegardes
(tests/test_forge.py) : CalcStat (home/move_mon.asm) et GrowthRateTable
(data/growth_rates.asm).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from pokeblue.knowledge.gen1_data import (
    CHARMAP,
    LEARNSETS,
    MOVES,
    SPECIES,
    SPECIES_IDS,
    TRAINER_CLASSES,
)
from pokeblue.state import ram_symbols as sym

OPP_ID_OFFSET = 200          # constants/trainer_constants.asm
NAME_TERMINATOR = 0x50       # « @ » de la charmap
PARTY_TERMINATOR = 0xFF
# data/growth_rates.asm : (a, b, c, d, e) pour exp = a/b·n³ + c·n² + d·n − e
GROWTH_RATES = {
    "GROWTH_MEDIUM_FAST": (1, 1, 0, 0, 0),
    "GROWTH_SLIGHTLY_FAST": (3, 4, 10, 0, 30),
    "GROWTH_SLIGHTLY_SLOW": (3, 4, 20, 0, 70),
    "GROWTH_MEDIUM_SLOW": (6, 5, -15, 100, 140),
    "GROWTH_FAST": (4, 5, 0, 0, 0),
    "GROWTH_SLOW": (5, 4, 0, 0, 0),
}
TRAINER_IDS = {name: cid for cid, name in TRAINER_CLASSES.items()}
MAX_STAT_EXP = 65_535       # expérience de stat : 2 octets


def exp_for_level(growth: str, level: int) -> int:
    a, b, c, d, e = GROWTH_RATES[growth]
    return max(0, level ** 3 * a // b + c * level ** 2 + d * level - e)


def stat_exp_bonus(stat_exp: int) -> int:
    """ceil(sqrt(stat exp)), plafonné à 255 (CalcStat)."""
    return min(255, math.isqrt(stat_exp - 1) + 1 if stat_exp else 0)


def hp_dv(dvs: tuple[int, int, int, int]) -> int:
    atk, dfn, spd, spc = dvs
    return (atk & 1) << 3 | (dfn & 1) << 2 | (spd & 1) << 1 | (spc & 1)


def calc_stat(base: int, dv: int, stat_exp: int, level: int, is_hp: bool) -> int:
    value = ((base + dv) * 2 + stat_exp_bonus(stat_exp) // 4) * level // 100
    return value + (level + 10 if is_hp else 5)


def moves_at_level(species: int, level: int) -> list[int]:
    """Les 4 dernières attaques apprises à ce niveau (attaques de départ + learnset)."""
    known = list(SPECIES[species].start_moves)
    for lv, move in LEARNSETS.get(species, ()):
        if lv <= level and move not in known:
            known.append(move)
    return known[-4:]


@dataclass
class ForgedMon:
    species: str
    level: int
    moves: list[str] | None = None        # None : learnset jusqu'au niveau
    dvs: tuple[int, int, int, int] | None = None
    stat_exp: int = 0                     # même valeur pour les 5 stats

    def resolve(self, rng: random.Random) -> tuple[int, list[int], tuple[int, int, int, int]]:
        sid = SPECIES_IDS[self.species]
        from pokeblue.knowledge.gen1_data import MOVE_IDS

        moves = [MOVE_IDS[m] for m in self.moves] if self.moves else moves_at_level(sid, self.level)
        dvs = self.dvs or tuple(rng.randrange(16) for _ in range(4))
        return sid, moves, dvs


def _encode_name(text: str) -> bytes:
    raw = bytes(CHARMAP[c] for c in text[:sym.NAME_LENGTH - 1])
    return (raw + bytes([NAME_TERMINATOR])).ljust(sym.NAME_LENGTH, bytes([NAME_TERMINATOR]))


def party_bytes(team: list[ForgedMon], seed: int = 0) -> dict[int, bytes]:
    """Octets à écrire (adresse → données) pour l'équipe : nombre, espèces, structures,
    surnoms (nom d'espèce). PV pleins, sans statut."""
    rng = random.Random(seed)
    writes: dict[int, bytes] = {}
    ids = []
    for i, mon in enumerate(team[:sym.PARTY_LENGTH]):
        sid, moves, dvs = mon.resolve(rng)
        s = SPECIES[sid]
        ids.append(sid)
        level = mon.level
        stats = [calc_stat(s.hp, hp_dv(dvs), mon.stat_exp, level, True),
                 calc_stat(s.attack, dvs[0], mon.stat_exp, level, False),
                 calc_stat(s.defense, dvs[1], mon.stat_exp, level, False),
                 calc_stat(s.speed, dvs[2], mon.stat_exp, level, False),
                 calc_stat(s.special, dvs[3], mon.stat_exp, level, False)]
        struct = bytearray(sym.PARTYMON_STRUCT_LENGTH)
        struct[sym.MON_SPECIES] = sid
        struct[sym.MON_HP:sym.MON_HP + 2] = stats[0].to_bytes(2, "big")
        struct[sym.MON_BOX_LEVEL] = level
        struct[sym.MON_TYPE1], struct[sym.MON_TYPE2] = s.types
        struct[sym.MON_CATCH_RATE] = s.catch_rate
        padded = (moves + [0, 0, 0, 0])[:4]
        struct[sym.MON_MOVES:sym.MON_MOVES + 4] = bytes(padded)
        struct[sym.MON_EXP:sym.MON_EXP + 3] = exp_for_level(s.growth_rate, level).to_bytes(3, "big")
        for field in ("MON_HP_EXP", "MON_ATK_EXP", "MON_DEF_EXP", "MON_SPD_EXP",
                      "MON_SPC_EXP"):
            off = getattr(sym, field)
            struct[off:off + 2] = min(mon.stat_exp, MAX_STAT_EXP).to_bytes(2, "big")
        struct[sym.MON_DVS] = dvs[0] << 4 | dvs[1]
        struct[sym.MON_DVS + 1] = dvs[2] << 4 | dvs[3]
        struct[sym.MON_PP:sym.MON_PP + 4] = bytes(MOVES[m].pp if m else 0 for m in padded)
        struct[sym.MON_LEVEL] = level
        for k, value in enumerate(stats):
            off = sym.MON_STATS + 2 * k
            struct[off:off + 2] = value.to_bytes(2, "big")
        writes[sym.W_PARTY_MON1 + i * sym.PARTYMON_STRUCT_LENGTH] = bytes(struct)
        writes[sym.W_PARTY_MON_NICKS + i * sym.NAME_LENGTH] = _encode_name(s.name.replace("_", " "))
    writes[sym.W_PARTY_COUNT] = bytes([len(ids)])
    writes[sym.W_PARTY_SPECIES] = bytes(ids + [PARTY_TERMINATOR])
    return writes


def write_bytes(emu, writes: dict[int, bytes]) -> None:
    for address, data in writes.items():
        for k, b in enumerate(data):
            emu.write(address + k, b)


def write_party(emu, team: list[ForgedMon], seed: int = 0) -> None:
    write_bytes(emu, party_bytes(team, seed))


def bag_bytes(items: dict[str, int]) -> dict[int, bytes]:
    """Sac remplacé par `items` (nom pokered → quantité), terminé par 0xFF."""
    from pokeblue.knowledge.gen1_data import ITEM_IDS

    pairs = [(ITEM_IDS[name], min(qty, 99)) for name, qty in items.items() if qty > 0]
    pairs = pairs[:sym.BAG_ITEM_CAPACITY]
    raw = bytes(b for item, qty in pairs for b in (item, qty)) + bytes([PARTY_TERMINATOR])
    return {sym.W_NUM_BAG_ITEMS: bytes([len(pairs)]), sym.W_BAG_ITEMS: raw}


def arm_battle(emu, trainer_class: str, party_no: int) -> None:
    """Arme un combat de dresseur avec l'équipe actuelle du joueur (PV, PP et statuts
    conservés) : il démarre au prochain tour de la boucle de l'overworld."""
    emu.write(sym.W_CUR_OPPONENT, OPP_ID_OFFSET + TRAINER_IDS[trainer_class])
    emu.write(sym.W_TRAINER_NO, party_no)


def forge_battle(emu, team: list[ForgedMon], trainer_class: str, party_no: int,
                 seed: int = 0) -> None:
    """Écrit l'équipe et arme le combat ; il démarre au prochain tour de la boucle de
    l'overworld (l'émulateur doit être dans l'overworld, hors script)."""
    write_party(emu, team, seed)
    arm_battle(emu, trainer_class, party_no)
