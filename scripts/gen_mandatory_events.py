"""Événements obligatoires pour finir le jeu → src/pokeblue/knowledge/game_events.yaml.

    PYTHONPATH=src python scripts/gen_mandatory_events.py [--trace logs/…/trace.pkl]

Un dresseur (ou une scène déclenchée par la position, ou une porte) est obligatoire si,
en interdisant les cases où il se déclenche, il n'existe plus aucun chemin de Bourg
Palette à la case où une étape obligatoire s'accomplit. Les chemins sont ceux de
`knowledge.navigation`, avec la progression exacte de la partie juste avant l'étape
(`--trace` : une partie complète du professeur, rejouée si le fichier manque).

Champ de vision : portée du `trainer` dans scripts/*.asm, dans la direction de l'objet ;
le jeu ignore les obstacles sur cette ligne. L'histoire (STORY) est relevée à la main
dans les scripts et vérifiée ici : chaque événement est levé dans toutes les parties finies.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import re
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import yaml

from pokeblue.knowledge.gen1_data import EVENT_IDS, EVENTS, ITEM_IDS, MAPS, TOGGLE_IDS
from pokeblue.knowledge.maps import MapObject, load_map, map_names
from pokeblue.knowledge.navigation import DIRECTIONS, Navigator, Square, block_events
from pokeblue.knowledge.puzzles import puzzle

POKERED = next(iter(sorted(Path(".cache/pokered").glob("pokered-*"))), None)
OUT = Path("src/pokeblue/knowledge/game_events.yaml")
START = Square("PALLET_TOWN", 5, 6)
# Étapes du professeur dont le jeu peut se passer (progression.yaml les suit quand même).
CHOICES = {"beat_cerulean_rocket", "ss_anne_rival", "get_bike_voucher", "get_bicycle", "get_hm05_flash",
           "get_hm02_fly", "get_master_ball", "get_lapras", "catch_zapdos", "route22_rival_2", "beat_cerulean_rival"}
# Scènes et combats déclenchés par la position (dbmapcoord des scripts cités).
SCENES = {
    "EVENT_BEAT_CERULEAN_RIVAL": ("CERULEAN_CITY", [(20, 6), (21, 6)]),              # CeruleanCityCoords2
    "EVENT_BEAT_CERULEAN_ROCKET_THIEF": ("CERULEAN_CITY", [(30, 7), (30, 9)]),       # CeruleanCityCoords1
    "EVENT_GOT_NUGGET": ("ROUTE_24", [(10, 15)]),                                    # Route24DefaultScript
    "EVENT_BEAT_MT_MOON_EXIT_SUPER_NERD": ("MT_MOON_B2F", [(13, 8)]),                # MtMoonB2FDefaultScript
    "EVENT_BEAT_POKEMON_TOWER_RIVAL": ("POKEMON_TOWER_2F", [(15, 5), (14, 6)]),
    "EVENT_BEAT_SILPH_CO_RIVAL": ("SILPH_CO_7F", [(3, 2), (3, 3)]),
    # Le 1er combat n'y est pas : il est annulé dès que Pierre est battu (PewterGym.asm).
    "EVENT_BEAT_ROUTE22_RIVAL_2ND_BATTLE": ("ROUTE_22", [(29, 4), (29, 5)]),
}
# Une étape de l'histoire, dans l'ordre : événement → libellé.
STORY = {
    "EVENT_OAK_APPEARED_IN_PALLET": "Le Prof. Chen arrête le joueur",
    "EVENT_FOLLOWED_OAK_INTO_LAB": "Suivre le Prof. Chen au labo",
    "EVENT_OAK_ASKED_TO_CHOOSE_MON": "Le Prof. Chen propose trois Pokémon",
    "EVENT_GOT_STARTER": "Choisir son Pokémon",
    "EVENT_BATTLED_RIVAL_IN_OAKS_LAB": "Combat contre le rival au labo",
    "EVENT_GOT_OAKS_PARCEL": "Prendre le colis à Jadielle",
    "EVENT_OAK_GOT_PARCEL": "Livrer le colis",
    "EVENT_GOT_POKEDEX": "Recevoir le Pokédex",
    "EVENT_BEAT_BROCK": "Battre Pierre",
    "EVENT_BEAT_MISTY": "Battre Ondine",
    "EVENT_BILL_SAID_USE_CELL_SEPARATOR": "Parler à Léo transformé",
    "EVENT_USED_CELL_SEPARATOR_ON_BILL": "Lancer la machine de Léo",
    "EVENT_GOT_SS_TICKET": "Recevoir le Passe Bateau",
    "EVENT_RUBBED_CAPTAINS_BACK": "Masser le dos du capitaine",
    "EVENT_GOT_HM01": "Recevoir la CS01 Coupe",
    "EVENT_1ST_LOCK_OPENED": "Premier interrupteur de Carmin",
    "EVENT_2ND_LOCK_OPENED": "Second interrupteur de Carmin",
    "EVENT_BEAT_LT_SURGE": "Battre le Major Bob",
    "EVENT_BEAT_ERIKA": "Battre Érika",
    "EVENT_BEAT_GHOST_MAROWAK": "Apaiser l'Ossatueur",
    "EVENT_RESCUED_MR_FUJI": "Délivrer M. Fuji",
    "EVENT_GOT_POKE_FLUTE": "Recevoir la Pokéflûte",
    "EVENT_BEAT_KOGA": "Battre Koga",
    "EVENT_GOT_HM03": "Trouver la CS03 Surf",
    "EVENT_GAVE_GOLD_TEETH": "Rendre les Dents d'Or",
    "EVENT_GOT_HM04": "Recevoir la CS04 Force",
    "EVENT_BEAT_SILPH_CO_GIOVANNI": "Battre Giovanni à Sylphe SARL",
    "EVENT_BEAT_SABRINA": "Battre Morgane",
    "EVENT_BEAT_BLAINE": "Battre Auguste",
    "EVENT_BEAT_VIRIDIAN_GYM_GIOVANNI": "Battre Giovanni à Jadielle",
    "EVENT_BEAT_LORELEIS_ROOM_TRAINER_0": "Battre Olga",
    "EVENT_BEAT_BRUNOS_ROOM_TRAINER_0": "Battre Aldo",
    "EVENT_BEAT_AGATHAS_ROOM_TRAINER_0": "Battre Agatha",
    "EVENT_BEAT_LANCE": "Battre Peter",
    "EVENT_BEAT_CHAMPION_RIVAL": "Battre le Champion",
}
# Tout le Repaire Rocket ne donne que le Scope Sylphe. Une Poképoupée (Céladopole, 4F) met
# fin au combat contre l'Ossatueur sans lui : ItemUsePokeDoll laisse wBattleResult à 0, et
# PokemonTower6FMarowakBattleScript lève EVENT_BEAT_GHOST_MAROWAK (vérifié en jeu le 27/12).
SKIPPABLE = {
    "EVENT_FOUND_ROCKET_HIDEOUT": "Trouver le Repaire Rocket",
    "EVENT_BEAT_ROCKET_HIDEOUT_4_TRAINER_2": "Battre le Rocket qui a la Clé Ascenseur",
    "EVENT_ROCKET_DROPPED_LIFT_KEY": "Faire tomber la Clé Ascenseur",
    "EVENT_BEAT_ROCKET_HIDEOUT_4_TRAINER_0": "Battre le 1er garde de Giovanni",
    "EVENT_BEAT_ROCKET_HIDEOUT_4_TRAINER_1": "Battre le 2e garde de Giovanni",
    "EVENT_ROCKET_HIDEOUT_4_DOOR_UNLOCKED": "Ouvrir la porte de Giovanni au Repaire",
    "EVENT_BEAT_ROCKET_HIDEOUT_GIOVANNI": "Battre Giovanni au Repaire",
    # La Pépite est donnée avant le combat : on peut le perdre, le Rocket n'arrête plus (Route24.asm).
    "EVENT_BEAT_ROUTE24_ROCKET": "Battre le Rocket du pont",
}
SCENE_LABELS = {
    "EVENT_BEAT_CERULEAN_RIVAL": "Battre le rival à Azuria",
    "EVENT_BEAT_CERULEAN_ROCKET_THIEF": "Battre le voleur Rocket d'Azuria",
    "EVENT_GOT_NUGGET": "Recevoir la Pépite du pont",
    "EVENT_BEAT_MT_MOON_EXIT_SUPER_NERD": "Battre l'Intello aux fossiles",
    "EVENT_BEAT_POKEMON_TOWER_RIVAL": "Battre le rival à la Tour",
    "EVENT_BEAT_SILPH_CO_RIVAL": "Battre le rival à Sylphe SARL",
    "EVENT_BEAT_ROUTE22_RIVAL_2ND_BATTLE": "Battre le rival sur la Route 22, avant la Ligue",
}
# Scripts partagés, hors de scripts/<Carte>.asm.
ENGINE_MAPS = {"vermilion_gym_trash": "VERMILION_GYM", "cinnabar_gym_quiz": "CINNABAR_GYM",
               "hall_of_fame": "HALL_OF_FAME"}
# L'un ou l'autre suffit.
EITHER = {
    "Prendre un fossile": ["EVENT_GOT_DOME_FOSSIL", "EVENT_GOT_HELIX_FOSSIL"],
    "Réveiller un Ronflex": ["EVENT_BEAT_ROUTE12_SNORLAX", "EVENT_BEAT_ROUTE16_SNORLAX"],
}
# Levés par le jeu lui-même en passant : rien à faire de plus que l'étape d'avant.
AUTOMATIC = {
    "EVENT_FOLLOWED_OAK_INTO_LAB_2", "EVENT_1ST_ROUTE22_RIVAL_BATTLE", "EVENT_ROUTE22_RIVAL_WANTS_BATTLE",
    "EVENT_MET_BILL", "EVENT_MET_BILL_2", "EVENT_LEFT_BILLS_HOUSE_AFTER_HELPING", "EVENT_SS_ANNE_LEFT",
    "EVENT_STARTED_WALKING_OUT_OF_DOCK", "EVENT_WALKED_PAST_GUARD_AFTER_SS_ANNE_LEFT",
    "EVENT_RESCUED_MR_FUJI_2", "EVENT_IN_SAFARI_ZONE",
    "EVENT_VIRIDIAN_GYM_OPEN", "EVENT_2ND_ROUTE22_RIVAL_BATTLE", "EVENT_BEAT_LANCES_ROOM_TRAINER_0",
    "EVENT_AUTOWALKED_INTO_LORELEIS_ROOM", "EVENT_AUTOWALKED_INTO_BRUNOS_ROOM",
    "EVENT_AUTOWALKED_INTO_AGATHAS_ROOM", "EVENT_LANCES_ROOM_LOCK_DOOR",
    *(f"EVENT_PASSED_{b}BADGE_CHECK" for b in ("CASCADE", "THUNDER", "RAINBOW", "SOUL", "MARSH", "VOLCANO", "EARTH")),
}


# ── Dresseurs : événement, portée, position ──────────────────────────────────

def trainer_objects() -> dict[str, tuple[str, MapObject, int]]:
    """Événement → (carte, dresseur, portée de son regard)."""
    trainers = {}
    for name in map_names():
        data = load_map(name)
        script = POKERED / "scripts" / f"{data.label}.asm"
        if not script.exists():
            continue
        text = script.read_text(encoding="utf-8")
        labels = {const: label for label, const in re.findall(r"dw_const\s+(\w+),\s+(TEXT_\w+)", text)}
        headers = {h: (e, int(r)) for h, e, r in re.findall(
            r"^(\w+):\s*\n\s*trainer\s+(EVENT_\w+),\s*(\d+)", text, re.M)}
        for obj in data.objects:
            body = re.search(rf"^{labels.get(obj.text, '-')}:.*?(?=^\w+:|\Z)", text, re.M | re.S)
            header = body and re.search(r"ld hl, (\w+)", body[0])
            if obj.trainer is None or not header or header[1] not in headers:
                continue
            event, sight = headers[header[1]]
            trainers[event] = (name, obj, sight)
    return trainers


def trainer_zones() -> dict[str, tuple[str, frozenset]]:
    """Événement → (carte, cases où le dresseur attaque)."""
    zones = {}
    for event, (name, obj, sight) in trainer_objects().items():
        dx, dy = DIRECTIONS.get(obj.range_or_direction.lower(), (0, 0))
        zones[event] = (name, frozenset((obj.x + dx * i, obj.y + dy * i) for i in range(1, sight + 1))
                        if (dx, dy) != (0, 0) else frozenset())
    return zones


def door_zones() -> dict[str, tuple[str, frozenset]]:
    """Portes à carte, questions d'Auguste, rochers à pousser : cases de la porte fermée."""
    out: dict[str, tuple[str, set]] = {}
    for ev in block_events():
        if ev.get("key") or ev.get("quiz") or ev.get("solvable_with"):
            bx, by = ev["block"]
            out.setdefault(ev["event"], (ev["map"], set()))[1].update(
                (2 * bx + i, 2 * by + j) for i in range(2) for j in range(2))
    return {e: (m, frozenset(sq)) for e, (m, sq) in out.items()}


def maps_of_events() -> dict[str, list[str]]:
    """Carte dont le script lève (à défaut, consulte) l'événement ; UNUSED : aucun script."""
    labels = {load_map(n).label: n for n in map_names()}
    seen: dict[str, dict[str, int]] = {}
    for script in (s for d in ("scripts", "engine", "home") for s in sorted((POKERED / d).rglob("*.asm"))):
        for line in script.read_text(encoding="utf-8").splitlines():
            code = line.split(";")[0]
            weight = 2 if re.search(r"SetEvent|\btrainer\b", code) else 1
            for event in re.findall(r"EVENT_\w+", code):
                name = labels.get(script.stem) or ENGINE_MAPS.get(script.stem)
                found = seen.setdefault(event, {})
                if name:
                    found[name] = max(weight, found.get(name, 0))
    for event, (name, _) in door_zones().items():    # portes d'Auguste : numéro calculé, jamais nommé
        seen.setdefault(event, {name: 1})
    out: dict[str, list[str]] = {}
    for _, event in sorted(EVENTS.items()):
        found = seen.get(event)
        name = "UNUSED" if found is None else max(found, key=found.get, default="OTHER")
        out.setdefault(name, []).append(event)
    return out


# ── Chemins ───────────────────────────────────────────────────────────────────

SNORLAX = sum(1 << TOGGLE_IDS[t] for t in ("TOGGLE_ROUTE_12_SNORLAX", "TOGGLE_ROUTE_16_SNORLAX"))


def standing(progress):
    """La Pokéflûte réveille l'un ou l'autre Ronflex : aucun des deux trajets n'est imposé."""
    if ITEM_IDS["POKE_FLUTE"] in progress.items:
        return replace(progress, hidden_objects=progress.hidden_objects | SNORLAX)
    return progress


class World:
    """Toutes les cases accessibles depuis Bourg Palette avec une progression, et leurs
    voisines : calculées une fois, puis parcourues en interdisant telle ou telle zone."""

    def __init__(self, progress, levers: bool = False) -> None:
        """`levers` : avec les interrupteurs du Manoir, qui inversent ses barrières. Un nœud
        est une case et l'état de ces barrières (0 ou 1)."""
        progress = standing(progress)
        sides, switches = [Navigator(progress)], puzzle("mansion_switches")
        if levers:
            sides.append(Navigator(replace(progress, events=progress.events ^ (1 << EVENT_IDS[switches["event"]]))))
        squares = {Square(*sq) for sq in switches["squares"]} if levers else set()
        self.edges: dict[tuple[Square, int], list] = {}
        queue = [(START, 0)]
        while queue:
            node = sq, side = queue.pop()
            if node in self.edges:
                continue
            around = [(nxt, side) for nxt in sides[side].neighbors(sq)]
            if sq in squares:
                around.append((sq, 1 - side))
            self.edges[node] = around
            queue += around

    def reached(self, target: Square, *zones: tuple[str, frozenset]) -> set | None:
        """Cases (carte, x, y) d'un plus court chemin, None s'il n'y en a pas."""
        closed = {(name, *sq) for name, squares in zones for sq in squares}
        parents, queue = {(START, 0): None}, deque([(START, 0)])
        while queue:
            node = queue.popleft()
            sq = node[0]
            if sq.map == target.map and abs(sq.x - target.x) + abs(sq.y - target.y) <= 1:
                path = set()
                while node is not None:
                    path.add((node[0].map, node[0].x, node[0].y))
                    node = parents[node]
                return path
            for nxt in self.edges[node]:
                if nxt not in parents and (nxt[0].map, nxt[0].x, nxt[0].y) not in closed:
                    parents[nxt] = node
                    queue.append(nxt)
        return None


def crossed(job) -> tuple[str, list[str]]:
    """Déclencheurs qu'aucun chemin vers cette étape n'évite. Seuls ceux du premier chemin
    trouvé peuvent l'être : ce chemin évite les autres."""
    milestone, progress, square, zones, closed = job
    world, target = World(progress, levers=milestone == "get_secret_key"), Square(*square)
    path = world.reached(target, *closed)
    if path is None:
        return milestone, ["INACCESSIBLE"]
    return milestone, [e for e, zone in zones.items() if any((zone[0], *sq) in path for sq in zone[1])
                       and world.reached(target, zone, *closed) is None]


def play(seed: int, out: Path) -> None:
    """Partie complète du professeur : progression et case juste avant chaque jalon."""
    from pokeblue.emulator.core import Emulator
    from pokeblue.knowledge.navigation import Progress
    from pokeblue.knowledge.progression import completed
    from pokeblue.orchestrator.core import Orchestrator
    from pokeblue.state.game_state import GameState

    teacher, seen, rows, before = Orchestrator(seed=seed), set(), [], None
    with Emulator("ROMs/PokemonBlue.gb") as emu:
        emu.load_state("states/PokemonBlue.gb.state")
        emu.tick(random.Random(seed).randrange(601))
        for step in range(150_000):
            state = GameState.from_memory(emu.snapshot())
            if step % 5 == 0:
                progress = Progress.from_state(state)
                for m in completed(progress):
                    if m.id not in seen and before:
                        seen.add(m.id)
                        rows.append((m.id, step, *before))
                if "beat_champion" in seen:
                    break
                if state.battle is None:
                    before = progress, (MAPS[state.map_id].name, state.x, state.y)
            button = teacher.step(state)
            emu.act(button) if button else emu.tick(24)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(rows))


def finished_games(reports: list[Path]) -> list[set[str]]:
    return [set(r["events"]) for p in reports for r in json.loads(p.read_text(encoding="utf-8"))["results"]
            if r["stop_reason"] == "champion" and r.get("events")]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, default=Path("logs/eval/mandatory-trace.pkl"))
    p.add_argument("--reports", type=Path, nargs="*",
                   default=[Path("logs/eval/speed-1/report.json"), Path("logs/eval/speed-2/report.json")])
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if not args.trace.exists():
        play(506, args.trace)
    trainers, doors = trainer_zones(), door_zones()
    scenes = {e: (m, frozenset(sq)) for e, (m, sq) in SCENES.items() if e in EVENT_IDS}
    zones = {**trainers, **doors, **scenes}
    jobs = [(m, progress, square, zones, []) for m, _, progress, square in pickle.loads(args.trace.read_bytes())
            if m not in CHOICES]
    # Route Victoire : la seconde barrière du 2F s'ouvre avec un rocher tombé du 3F, à pousser
    # dans le trou (23, 15). Il faut donc y arriver barrière fermée (VictoryRoad3F.asm).
    lorelei = next(j for j in jobs if j[0] == "beat_lorelei")
    fall = ("chute_du_rocher", lorelei[1], ("VICTORY_ROAD_3F", 23, 15), zones,
            [doors["EVENT_VICTORY_ROAD_2_BOULDER_ON_SWITCH2"]])
    jobs.insert(jobs.index(lorelei), fall)
    needed: dict[str, str] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for milestone, events in pool.map(crossed, jobs):
            print(f"{milestone:24} {', '.join(e.removeprefix('EVENT_') for e in events)}", flush=True)
            for e in events if events != ["INACCESSIBLE"] else ():
                needed.setdefault(e, "beat_lorelei" if milestone == "chute_du_rocher" else milestone)
    if "EVENT_VICTORY_ROAD_2_BOULDER_ON_SWITCH2" in needed:   # levé quand le rocher tombe dans le trou
        needed["EVENT_VICTORY_ROAD_3_BOULDER_ON_SWITCH2"] = "beat_lorelei"
        doors["EVENT_VICTORY_ROAD_3_BOULDER_ON_SWITCH2"] = ("VICTORY_ROAD_3F", frozenset({(23, 15)}))
    leaders = set()
    for script in (POKERED / "scripts").glob("*Gym.asm"):      # le champion battu, ses dresseurs s'écartent
        for _, first, last in re.findall(r"(SetEventRange|SetEvents) (EVENT_BEAT_\w+_TRAINER_\d+), (EVENT_\w+)",
                                            script.read_text(encoding="utf-8")):
            leaders |= {EVENTS[i] for i in range(EVENT_IDS[first], EVENT_IDS[last] + 1) if i in EVENTS}
    fights = [e for e in needed if e in trainers and e not in STORY]
    result = {
        "story": STORY | {e: SCENE_LABELS[e] for e in needed if e in SCENE_LABELS},
        "either": EITHER,
        "skippable": SKIPPABLE,
        "trainers": {e: needed[e] for e in sorted(fights, key=EVENT_IDS.get)},
        "doors": {e: needed[e] for e in sorted((e for e in needed if e in doors), key=EVENT_IDS.get)},
        "automatic": sorted((AUTOMATIC | leaders) - set(fights) - set(STORY), key=EVENT_IDS.get),
        "maps": maps_of_events(),
    }
    every = [*result["story"], *result["trainers"], *result["doors"], *result["automatic"]]
    games = finished_games(args.reports)
    missing = {e: sum(e not in g for g in games) for e in every if any(e not in g for g in games)}
    print({k: len(v) for k, v in result.items()}, f"; {len(games)} parties finies ; absents : {missing or 'aucun'}")
    head = ("# Événements obligatoires pour finir le jeu. Généré par scripts/gen_mandatory_events.py.\n"
            "# story : histoire ; either : l'un des deux suffit ; skippable : histoire évitable ; trainers, doors : inévitables sur le\n"
            "# chemin de l'étape indiquée ; automatic : levés par le jeu en passant ; maps : où.\n")
    OUT.write_text(head + yaml.safe_dump(result, allow_unicode=True, sort_keys=False, width=110), encoding="utf-8")


if __name__ == "__main__":
    main()
