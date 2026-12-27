"""Valeur d'une attaque pour son utilisateur, avant de regarder la cible."""

from __future__ import annotations

from pokeblue.knowledge.gen1_data import MOVES, SPECIES, TYPE_NAMES, type_multiplier

HIGH_CRIT = {"KARATE_CHOP", "RAZOR_LEAF", "CRABHAMMER", "SLASH"}   # data/battle/critical_hit_moves.asm
# Un tour perdu à se charger (Tunnel, Lance-Soleil…) ou à se reposer (Ultralaser).
TWO_TURNS = {"CHARGE_EFFECT", "FLY_EFFECT", "HYPER_BEAM_EFFECT"}


# Attaques des CS : une fois apprises, le jeu refuse de les effacer (« HM techniques can't be deleted! »).
HM_MOVES = {"CUT", "FLY", "SURF", "STRENGTH", "FLASH"}
SPARE_MOVE = 0.02        # valeur d'une attaque qui n'est la meilleure contre aucun type (ses PP)


def crit_factor(move_id: int, mon) -> float:
    """Dégâts moyens rapportés à un coup normal. Un coup critique double le niveau, et sa
    chance dépend de la Vitesse de base de l'espèce (CriticalHitTest, engine/battle/core.asm)."""
    species = SPECIES.get(mon.species)
    if species is None:
        return 1.0
    rate = species.speed * 4 if MOVES[move_id].name in HIGH_CRIT else species.speed / 2
    return 1 + min(rate, 255) / 256 * mon.level / (mon.level + 5)


def move_power(move_id: int, mon) -> float:
    """Puissance attendue par tour : type de l'utilisateur, coups critiques, tours perdus."""
    move = MOVES[move_id]
    stab = 1.5 if move.type in mon.types else 1.0
    return move.power * stab * crit_factor(move_id, mon) / (2 if move.effect in TWO_TURNS else 1)


def coverage(moves, mon) -> float:
    """Ce que vaut un jeu d'attaques : la meilleure contre chaque type, en moyenne. Quatre
    attaques Normal, même fortes, ne font rien à un Spectre."""
    power = {m: move_power(m, mon) * MOVES[m].accuracy / 100 for m in moves if m}
    best = [max((p * type_multiplier(MOVES[m].type, (t, t)) for m, p in power.items()), default=0.0)
            for t in TYPE_NAMES]
    return sum(best) / len(best) + SPARE_MOVE * sum(power.values())


def slot_to_forget(mon, new: int = 0) -> int | None:
    """Attaque à oublier pour apprendre `new` en gardant le meilleur jeu (None : que des CS)."""
    slots = [i for i, m in enumerate(mon.moves) if not m or MOVES[m].name not in HM_MOVES]
    return max(slots, key=lambda i: coverage([*mon.moves[:i], new, *mon.moves[i + 1:]], mon), default=None)


def worth_learning(mon, new: int) -> bool:
    slot = slot_to_forget(mon, new)
    return slot is not None and coverage([*mon.moves[:slot], new, *mon.moves[slot + 1:]], mon) > coverage(mon.moves, mon)
