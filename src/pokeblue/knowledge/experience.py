"""Expérience : courbes de croissance et rendement des rencontres sauvages."""

from __future__ import annotations

from pokeblue.knowledge.gen1_data import SPECIES, SPECIES_IDS, type_multiplier
from pokeblue.knowledge.maps import load_map

# data/growth_rates.asm : (a, b, c, d, e) pour exp = a/b·n³ + c·n² + d·n − e
GROWTH_RATES = {
    "GROWTH_MEDIUM_FAST": (1, 1, 0, 0, 0),
    "GROWTH_SLIGHTLY_FAST": (3, 4, 10, 0, 30),
    "GROWTH_SLIGHTLY_SLOW": (3, 4, 20, 0, 70),
    "GROWTH_MEDIUM_SLOW": (6, 5, -15, 100, 140),
    "GROWTH_FAST": (4, 5, 0, 0, 0),
    "GROWTH_SLOW": (5, 4, 0, 0, 0),
}
# data/wild/probabilities.asm : chances sur 256 de chacune des dix lignes d'une carte
WILD_CHANCES = (51, 51, 39, 25, 25, 25, 13, 13, 11, 3)


def exp_for_level(growth: str, level: int) -> int:
    a, b, c, d, e = GROWTH_RATES[growth]
    return max(0, level ** 3 * a // b + c * level ** 2 + d * level - e)


def exp_yield(species: str, level: int) -> int:
    """Expérience donnée par un Pokémon sauvage vaincu (engine/battle/experience.asm)."""
    return SPECIES[SPECIES_IDS[species]].base_exp * level // 7


def trainer_exp(team) -> int:
    """Expérience d'un dresseur battu : moitié plus que des Pokémon sauvages (BoostExp)."""
    return sum(exp_yield(mon.name, mon.level) * 3 // 2 for mon in team)


def wild_exp(map_name: str) -> float:
    """Expérience moyenne d'une rencontre à pied sur cette carte."""
    return sum(chance * exp_yield(species, level) for chance, (level, species)
               in zip(WILD_CHANCES, load_map(map_name).wild.grass, strict=True)) / 256


def wild_danger(map_name: str, types: tuple[int, ...]) -> float:
    """Efficacité moyenne, contre un Pokémon de ces types, des attaques des sauvages (supposées
    du type de chacun)."""
    return sum(chance * max(type_multiplier(t, types) for t in SPECIES[SPECIES_IDS[species]].types)
               for chance, (_, species) in zip(WILD_CHANCES, load_map(map_name).wild.grass, strict=True)) / 256


def wild_share(map_name: str, species: set[str]) -> float:
    """Part des rencontres à pied qui sont l'une de ces espèces."""
    return sum(chance for chance, (_, name) in zip(WILD_CHANCES, load_map(map_name).wild.grass, strict=True)
               if name in species) / 256
