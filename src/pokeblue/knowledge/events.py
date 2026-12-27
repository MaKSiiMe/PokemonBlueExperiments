"""Les 507 événements du jeu : lesquels sont obligatoires pour finir, et où ils ont lieu.

Données de `game_events.yaml`, calculées par `scripts/gen_mandatory_events.py`. Statuts :

- `mandatory` : à faire soi-même (histoire, arènes, dresseurs et portes inévitables) ;
- `either`    : un seul des deux suffit (fossiles, Ronflex) ;
- `automatic` : levé par le jeu en passant, dans toute partie finie ;
- `optional`  : le jeu se finit sans ;
- `unused`    : aucun script du jeu ne le lève.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import yaml

from pokeblue.knowledge.gen1_data import EVENTS

# Zones dans l'ordre de l'histoire : (nom, débuts de noms de cartes).
AREAS = (
    ("Bourg Palette", ("PALLET_TOWN", "OAKS_LAB", "REDS_HOUSE", "BLUES_HOUSE", "ROUTE_1$")),
    ("Jadielle et Route 22", ("VIRIDIAN_CITY", "VIRIDIAN_MART", "ROUTE_22", "ROUTE_2$", "ROUTE_2_")),
    ("Forêt de Jade", ("VIRIDIAN_FOREST",)),
    ("Argenta", ("PEWTER_", "MUSEUM_")),
    ("Route 3 et Mont Sélénite", ("ROUTE_3$", "ROUTE_4$", "MT_MOON")),
    ("Azuria", ("CERULEAN_CITY", "CERULEAN_GYM", "BIKE_SHOP")),
    ("Pont Pépite et maison de Léo", ("ROUTE_24", "ROUTE_25", "BILLS_HOUSE")),
    ("Carmin et Océane", ("ROUTE_6$", "ROUTE_11", "VERMILION_", "SS_ANNE_", "POKEMON_FAN_CLUB")),
    ("Grotte", ("ROUTE_9", "ROUTE_10", "ROCK_TUNNEL")),
    ("Lavanville et Route 8", ("ROUTE_8$", "MR_FUJIS_HOUSE")),
    ("Céladopole", ("CELADON_", "GAME_CORNER")),
    ("Repaire Rocket", ("ROCKET_HIDEOUT",)),
    ("Tour Pokémon", ("POKEMON_TOWER",)),
    ("Routes 12 à 15", ("ROUTE_12", "ROUTE_13", "ROUTE_14", "ROUTE_15")),
    ("Piste Cyclable", ("ROUTE_16", "ROUTE_17", "ROUTE_18")),
    ("Parmanie et Parc Safari", ("FUCHSIA_", "SAFARI_ZONE", "WARDENS_HOUSE")),
    ("Safrania", ("SAFFRON_", "FIGHTING_DOJO", "COPYCATS_HOUSE", "MR_PSYCHICS_HOUSE")),
    ("Sylphe SARL", ("SILPH_CO",)),
    ("Centrale", ("POWER_PLANT",)),
    ("Chenaux et Îles Écume", ("ROUTE_19", "ROUTE_20", "ROUTE_21", "SEAFOAM_ISLANDS")),
    ("Cramois'Île", ("CINNABAR_", "POKEMON_MANSION")),
    ("Arène de Jadielle", ("VIRIDIAN_GYM",)),
    ("Route Victoire", ("ROUTE_23", "VICTORY_ROAD")),
    ("Ligue Pokémon", ("LORELEIS_ROOM", "BRUNOS_ROOM", "AGATHAS_ROOM", "LANCES_ROOM", "CHAMPIONS_ROOM", "HALL_OF_FAME")),
    ("Grotte Azurée", ("CERULEAN_CAVE",)),
    ("Jamais levés par le jeu", ("UNUSED", "OTHER")),
)


# Noms français des lieux dans les libellés (début du nom de carte → lieu).
PLACES = (
    ("VIRIDIAN_FOREST", "Forêt de Jade"), ("VIRIDIAN_GYM", "Arène de Jadielle"), ("PEWTER_GYM", "Arène d'Argenta"),
    ("MT_MOON", "Mont Sélénite"), ("CERULEAN_GYM", "Arène d'Azuria"), ("VERMILION_GYM", "Arène de Carmin"),
    ("SS_ANNE", "Océane"), ("ROCK_TUNNEL", "Grotte"), ("CELADON_GYM", "Arène de Céladopole"),
    ("ROCKET_HIDEOUT", "Repaire Rocket"), ("POKEMON_TOWER", "Tour Pokémon"), ("FUCHSIA_GYM", "Arène de Parmanie"),
    ("SAFFRON_GYM", "Arène de Safrania"), ("FIGHTING_DOJO", "Dojo de Safrania"), ("SILPH_CO", "Sylphe SARL"),
    ("CINNABAR_GYM", "Arène de Cramois'Île"), ("POKEMON_MANSION", "Manoir"), ("VICTORY_ROAD", "Route Victoire"),
    ("LORELEIS_ROOM", "Salle d'Olga"), ("BRUNOS_ROOM", "Salle d'Aldo"), ("AGATHAS_ROOM", "Salle d'Agatha"),
    ("LANCES_ROOM", "Salle de Peter"),
)
PAIR_LABELS = {
    "EVENT_GOT_DOME_FOSSIL": "Fossile Dôme", "EVENT_GOT_HELIX_FOSSIL": "Fossile Nautile",
    "EVENT_BEAT_ROUTE12_SNORLAX": "Route 12", "EVENT_BEAT_ROUTE16_SNORLAX": "Route 16",
}


def place_of(map_name: str) -> str:
    for start, place in PLACES:
        if map_name.startswith(start):
            return f"{place} {map_name.removeprefix(start).strip('_').replace('_', ' ').title()}".strip()
    return map_name.replace("_", " ").title()


@cache
def data() -> dict:
    return yaml.safe_load(Path(__file__).with_name("game_events.yaml").read_text(encoding="utf-8"))


def area_of(map_name: str) -> int:
    return next(i for i, (_, starts) in enumerate(AREAS) for s in starts
                if map_name == s[:-1] or (not s.endswith("$") and map_name.startswith(s)))


def _label(event: str, map_name: str) -> str:
    """Nom lisible d'un événement sans libellé : « Repaire Rocket B2F : dresseur 1 »."""
    place = place_of(map_name)
    name = event.removeprefix("EVENT_")
    if name.startswith("BEAT_") and "_TRAINER_" in name:
        return f"{place} : dresseur {int(name.rsplit('_', 1)[1]) + 1}"
    if "_UNLOCKED_DOOR" in name:
        return f"{place} : porte {name.rsplit('DOOR', 1)[1] or 1}"
    if name.startswith("CINNABAR_GYM_GATE"):
        return f"{place} : porte {name[17]}"
    if "BOULDER_ON_SWITCH" in name:
        return f"{place} : rocher sur l'interrupteur {name.rsplit('SWITCH', 1)[1] or 1}"
    return name.replace("_", " ").capitalize()


@cache
def game_events() -> tuple[dict, ...]:
    """Tous les événements, par zone dans l'ordre de l'histoire : id, label, area, status
    et goal (l'accomplissement, commun aux deux événements d'une alternative)."""
    d = data()
    either = {e: label for label, pair in d["either"].items() for e in pair}
    mandatory = {*d["story"], *d["trainers"], *d["doors"]}
    automatic, story = set(d["automatic"]), list(d["story"])
    out = []
    for map_name, events in d["maps"].items():
        for event in events:
            status = ("unused" if map_name == "UNUSED" else "mandatory" if event in mandatory
                      else "either" if event in either else "automatic" if event in automatic else "optional")
            label = d["story"].get(event) or d["skippable"].get(event) or _label(event, map_name)
            if event in either:
                label = f"{either[event]} : {PAIR_LABELS[event]}"
            out.append({"id": event, "label": label, "area": area_of(map_name), "status": status,
                        "goal": either.get(event, event)})
    ids = {name: i for i, name in EVENTS.items()}
    rank = {e: i for i, e in enumerate(story)}
    return tuple(sorted(out, key=lambda e: (e["area"], e["id"] not in rank, rank.get(e["id"], 0), ids[e["id"]])))


def goals() -> tuple[tuple[str, ...], ...]:
    """Ce qu'il faut accomplir pour finir : un événement, ou l'un des deux d'une alternative."""
    d = data()
    return (*((e,) for e in (*d["story"], *d["trainers"], *d["doors"])), *(tuple(p) for p in d["either"].values()))
