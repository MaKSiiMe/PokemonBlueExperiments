"""Navigation entre cartes : graphe de cases, contraintes de progression, `path()`.

Un nœud est une case (carte, x, y). Les transitions reproduisent les règles du
moteur relevées dans pokered (voir tilesets.json et docs/knowledge.md) :

- marche : tuile praticable du tileset (coll_tiles), sans paire de tuiles interdite
  (dénivelés, TilePairCollisionsLand) ;
- corniche : saut d'une case dans le sens de la corniche (LedgeTiles, tileset
  OVERWORLD uniquement), à sens unique ;
- eau : tuiles d'eau, si la capacité SURF est disponible ; débarquement sur une
  tuile praticable ;
- arbre : tuile d'arbre coupable, si CUT est disponible ;
- warps : d'une case de warp à la case du warp d'arrivée ; entrer sur une case de
  warp dont la tuile est une porte ou un escalier (warp_tiles) téléporte aussitôt ;
  sinon on y marche puis on appuie vers le bord ou le tapis, voir `warp_push` (LAST_MAP : vers chaque
  carte qui mène à celle-ci) ; connexions : passage au bord de la carte voisine ;
- dalles tournantes (scripts `*ArrowTilePlayerMovement`) : seule issue, la case
  d'arrivée imposée ;
- ascenseurs : la sortie de la cabine mène à l'étage choisi au panneau, donc à
  chacun de ses étages (s'il exige un objet, comme la Clé Ascenseur, une fois obtenu).

Obstacles dépendant de la progression (`Progress`) : PNJ immobiles visibles (objets
activables masqués ou non ; un objet au sol ne bloque pas, on le ramasse en passant), rochers,
verrous scriptés (gates.yaml) et blocs remplacés selon un événement (block_events.yaml).
Une porte que le joueur sait ouvrir lui-même (Carte Magnétique en poche, quiz de
Cramois'Île, rocher à pousser avec Force) compte comme ouverte et figure dans
`MapGrid.doors` : à NavigationSkill de l'ouvrir. Les barrières du Manoir, elles, s'inversent
toutes ensemble : `reach` cherche un trajet en actionnant les interrupteurs.

Simplifications assumées : les PNJ qui se déplacent sont ignorés, un rocher bloque le
passage (sauf ceux que `push_plan` sait déplacer) et l'eau des Îles Écume emportée par le
courant est infranchissable tant que les rochers ne l'ont pas arrêté.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from enum import IntFlag
from functools import cache
from itertools import count
from pathlib import Path

import yaml

from pokeblue.knowledge.gen1_data import (
    EVENT_IDS,
    ITEM_IDS,
    MAP_IDS,
    MAPS,
    MOVE_IDS,
    SPECIES,
    TOGGLE_IDS,
)
from pokeblue.knowledge.maps import LAST_MAP, MapData, MapObject, load_map, map_names, world_rules
from pokeblue.knowledge.puzzles import puzzle
from pokeblue.state import ram_symbols as sym

KNOWLEDGE_DIR = Path(__file__).parent
DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
EDGE_OF = {"north": "up", "south": "down", "west": "left", "east": "right"}
OUTSIDE_TILESETS = ("OVERWORLD", "PLATEAU")          # CheckIfInOutsideMap
# Piste Cyclable : on n'y descend pas de vélo, donc pas de Surf (IsSurfingAllowed)
CYCLING_ROAD = ("ROUTE_16", "ROUTE_17", "ROUTE_18")
SLOPE = "ROUTE_17"                 # sans touche pressée, le vélo y redescend (home/overworld.asm)
# Eau entraînée par le courant jusqu'à ce que deux rochers soient tombés dans les trous
# (scripts/SeafoamIslandsB3F.asm, SeafoamIslandsB4F.asm).
CURRENTS = {
    "SEAFOAM_ISLANDS_B3F": ("EVENT_SEAFOAM3_BOULDER1_DOWN_HOLE", "EVENT_SEAFOAM3_BOULDER2_DOWN_HOLE"),
    "SEAFOAM_ISLANDS_B4F": ("EVENT_SEAFOAM4_BOULDER1_DOWN_HOLE", "EVENT_SEAFOAM4_BOULDER2_DOWN_HOLE"),
}
BOULDER_SPRITE = "SPRITE_BOULDER"
BOULDER_STAIRS = 0x15        # un rocher ne va pas sur un escalier (player_state.asm)


class Ability(IntFlag):
    """Capacités de terrain qui changent les déplacements possibles."""

    NONE = 0
    CUT = 1
    SURF = 2
    STRENGTH = 4


# Capacité → (attaque, badge exigé hors combat) : engine/menus/start_sub_menus.asm.
FIELD_MOVES = {
    Ability.CUT: ("CUT", "CASCADEBADGE"),
    Ability.SURF: ("SURF", "SOULBADGE"),
    Ability.STRENGTH: ("STRENGTH", "RAINBOWBADGE"),
}
# Vol ne change pas les cases accessibles : il raccourcit le trajet (NavigationSkill).
FLY = ("FLY", "THUNDERBADGE")


# Hors de ses salles, la Ligue est à refaire depuis le début : ses événements sont remis à
# zéro dans le hall (scripts/IndigoPlateauLobby.asm), qu'on n'a pas encore retraversé après
# une défaite. Le Champion, lui, reste battu (sauvegarde du Panthéon).
LEAGUE_ROOMS = ("LORELEIS_ROOM", "BRUNOS_ROOM", "AGATHAS_ROOM", "LANCES_ROOM", "CHAMPIONS_ROOM", "HALL_OF_FAME")
LEAGUE_EVENTS = sum(1 << EVENT_IDS[e] for e in (
    "EVENT_BEAT_LORELEIS_ROOM_TRAINER_0", "EVENT_BEAT_BRUNOS_ROOM_TRAINER_0",
    "EVENT_BEAT_AGATHAS_ROOM_TRAINER_0", "EVENT_BEAT_LANCES_ROOM_TRAINER_0", "EVENT_BEAT_LANCE",
    "EVENT_LANCES_ROOM_LOCK_DOOR"))


# Starter du rival → celui du joueur (le rival prend le type qui le bat).
PICKED_AGAINST = {"CHARMANDER": "BULBASAUR", "SQUIRTLE": "CHARMANDER", "BULBASAUR": "SQUIRTLE"}


def _badge_bit(name: str) -> int:
    return getattr(sym, f"BIT_{name}")


@dataclass(frozen=True)
class Progress:
    """Ce qui est débloqué dans la partie.

    `events = None` signifie « tous les drapeaux actifs » et `hidden_objects = None`
    « état initial des objets activables » ; `Progress.everything()` combine tous les
    déblocages (planification d'un trajet en fin de jeu).
    """

    events: int | None = 0            # bitset des drapeaux d'événement
    badges: int = 0
    items: frozenset[int] = frozenset()
    money: int = 0
    status_flags1: int = 0
    hidden_objects: int | None = None
    status_flags4: int = 0
    abilities: Ability = Ability.NONE
    starter: str | None = None         # choisi par le joueur (None : pas encore)

    @classmethod
    def from_state(cls, state, abilities: Ability | None = None) -> Progress:
        """Progression lue dans un GameState ; capacités déduites de l'équipe et des badges."""
        if abilities is None:
            known = {move for mon in state.party for move in mon.moves}
            abilities = Ability.NONE
            for ability, (move, badge) in FIELD_MOVES.items():
                if MOVE_IDS[move] in known and state.has_badge(_badge_bit(badge)):
                    abilities |= ability
        events = state.event_flags
        if MAPS[state.map_id].name not in LEAGUE_ROOMS:
            events &= ~LEAGUE_EVENTS
        return cls(
            events=events, badges=state.badges,
            items=frozenset(item for item, qty in state.bag if qty),
            money=state.money, status_flags1=state.status_flags1,
            hidden_objects=state.hidden_objects, abilities=abilities,
            status_flags4=state.status_flags4,
            starter=PICKED_AGAINST.get(SPECIES[state.rival_starter].name) if state.rival_starter else None,
        )

    @classmethod
    def everything(cls) -> Progress:
        return cls(events=None, badges=0xFF, items=frozenset(ITEM_IDS.values()),
                   money=999_999, status_flags1=0xFF, hidden_objects=-1, status_flags4=0xFF,
                   abilities=Ability.CUT | Ability.SURF | Ability.STRENGTH)

    def event(self, event: int) -> bool:
        return True if self.events is None else bool(self.events >> event & 1)

    def object_hidden(self, toggle: int, initially_visible: bool) -> bool:
        if self.hidden_objects is None:
            return not initially_visible
        return bool(self.hidden_objects >> toggle & 1)

    def satisfies(self, condition: dict) -> bool:
        """Condition au format de gates.yaml (toutes les clauses doivent être vraies)."""
        checks = [
            *(self.event(EVENT_IDS[e]) for e in condition.get("events", ())),
            *(not self.event(EVENT_IDS[e]) or self.events is None
              for e in condition.get("events_unset", ())),
            *(bool(self.badges >> _badge_bit(b) & 1) for b in condition.get("badges", ())),
            *(ITEM_IDS[i] in self.items for i in condition.get("items", ())),
            *(bool(self.status_flags1 >> getattr(sym, f) & 1)
              for f in condition.get("status_flags1", ())),
            *(bool(self.status_flags4 >> getattr(sym, f) & 1)
              for f in condition.get("status_flags4", ())),
            *(self.hidden_objects is not None and self.hidden_objects >> TOGGLE_IDS[t] & 1 == 1
              for t in condition.get("objects_hidden", ())),
            self.money >= condition.get("money", 0),
            "starters" not in condition or self.starter in condition["starters"],
        ]
        return all(checks)


# ── Données de connaissance ───────────────────────────────────────────────────

@cache
def gates() -> tuple[dict, ...]:
    return tuple(yaml.safe_load((KNOWLEDGE_DIR / "gates.yaml").read_text(encoding="utf-8"))["gates"])


@cache
def block_events() -> tuple[dict, ...]:
    data = yaml.safe_load((KNOWLEDGE_DIR / "block_events.yaml").read_text(encoding="utf-8"))
    return tuple(data["block_events"])


@dataclass(frozen=True)
class RoadTrainer:
    """Dresseur qui défie le joueur entré dans son champ de vision (trainer_sight.yaml)."""
    event: int                           # levé une fois battu
    map: str
    object: MapObject
    squares: tuple[Square, ...]


@cache
def road_trainers() -> tuple[RoadTrainer, ...]:
    zones = yaml.safe_load((KNOWLEDGE_DIR / "trainer_sight.yaml").read_text(encoding="utf-8"))
    return tuple(RoadTrainer(EVENT_IDS[event], zone["map"], load_map(zone["map"]).objects[zone["object"] - 1],
                             tuple(Square(zone["map"], *sq) for sq in zone["squares"]))
                 for event, zone in zones.items())


@cache
def holes() -> dict[str, dict[tuple[int, int], Square]]:
    """Carte → case trouée → point de chute (holes.yaml)."""
    out: dict[str, dict[tuple[int, int], Square]] = {}
    for hole in yaml.safe_load((KNOWLEDGE_DIR / "holes.yaml").read_text(encoding="utf-8"))["holes"]:
        out.setdefault(hole["map"], {})[tuple(hole["square"])] = Square(*hole["to"])
    return out


def can_fly(state) -> bool:
    return state.has_badge(_badge_bit(FLY[1])) and any(MOVE_IDS[FLY[0]] in mon.moves for mon in state.party)


def fly_towns(state) -> dict[Square, str]:
    """Case d'atterrissage → ville déjà visitée (wTownVisitedFlag : bit = n° de la carte)."""
    return {Square(name, x, y): name for name, (x, y) in world_rules()["rules"]["fly_squares"].items()
            if state.towns_visited >> MAP_IDS[name] & 1}


def bike_allowed(name: str) -> bool:
    rule = world_rules()["rules"]["bike"]
    return name in rule["maps"] or load_map(name).tileset in rule["tilesets"]


def gate_squares(gate: dict) -> list[tuple[int, int]]:
    squares = [tuple(sq) for sq in gate.get("squares", ())]
    if "rows" in gate:
        width = load_map(gate["map"]).square_width
        for row in gate["rows"]:
            last = min(row.get("x_max", width - 1), width - 1)
            squares += [(x, row["y"]) for x in range(last + 1)]
    return squares


def gate_open(gate: dict, progress: Progress) -> bool:
    if "open_when_any" in gate:
        return any(progress.satisfies(c) for c in gate["open_when_any"])
    return progress.satisfies(gate["open_when"])


@cache
def _warp_sources() -> dict[str, list[str]]:
    """Carte → cartes dont un warp y mène (résolution de LAST_MAP)."""
    sources: dict[str, list[str]] = {}
    for name in map_names():
        for warp in load_map(name).warps:
            if warp.map != LAST_MAP and name not in sources.setdefault(warp.map, []):
                sources[warp.map].append(name)
    return sources


@cache
def _last_map_candidates(name: str, at: tuple[int, int]) -> tuple[str, ...]:
    """Cartes d'où l'on a pu entrer par la porte située en `at`.

    LAST_MAP renvoie à wLastMap, la dernière carte extérieure quittée (home/overworld.asm :
    un escalier entre deux étages ne le change pas). Une porte (des cases de warp
    voisines) n'est empruntée que depuis les cartes dont un warp arrive sur elle : c'est ainsi qu'une porte de Route 22 mène à la Route 22 d'un côté et à
    la Route 23 de l'autre (le script Route22Gate règle wLastMap selon le côté).
    """
    warps = load_map(name).warps
    sources = _warp_sources().get(name, [])
    sources = [s for s in sources if load_map(s).tileset in OUTSIDE_TILESETS] or sources
    door = {at}
    while grown := {(w.x, w.y) for w in warps if (w.x, w.y) not in door
                    and any(abs(w.x - x) + abs(w.y - y) == 1 for x, y in door)}:
        door |= grown
    matches = []
    for source in sources:
        for sw in load_map(source).warps:
            if sw.map == name and 1 <= sw.warp <= len(warps):
                arrival = warps[sw.warp - 1]
                if any(abs(arrival.x - x) + abs(arrival.y - y) <= 1 for x, y in door):
                    matches.append(source)
                    break
    return tuple(matches) or tuple(sources)


# ── Grille d'une carte pour une progression donnée ────────────────────────────

@dataclass
class MapGrid:
    data: MapData
    tiles: list[bytearray]
    blocked: set[tuple[int, int]] = field(default_factory=set)
    boulders: set[tuple[int, int]] = field(default_factory=set)
    items: set[tuple[int, int]] = field(default_factory=set)   # objets au sol (à ramasser)
    doors: dict[tuple[int, int], dict] = field(default_factory=dict)   # portes à ouvrir en passant

    @classmethod
    def build(cls, name: str, progress: Progress,
              live: dict[int, tuple[int, int]] | None = None) -> MapGrid:
        """`live` : positions courantes (n° d'objet → case) des PNJ de la carte, lues en
        RAM ; elles remplacent les positions initiales (un dresseur qui s'est avancé
        reste là où il s'est arrêté)."""
        data = load_map(name)
        tiles = [bytearray(row) for row in data.tiles]
        squares_of = bytes.fromhex(world_rules()["tilesets"][data.tileset]["block_squares"])
        doors: dict[tuple[int, int], dict] = {}
        for ev in block_events():
            if ev["map"] != name:
                continue
            active = progress.event(EVENT_IDS[ev["event"]])
            bx, by = ev["block"]
            solvable = ev.get("solvable_with")
            openable = (solvable and progress.abilities & Ability[solvable]) or ev.get("quiz") \
                or (ev.get("key") and ITEM_IDS[ev["key"]] in progress.items)
            if openable and not active:
                active = True   # le joueur peut l'ouvrir : on planifie comme si c'était fait
                doors[bx, by] = ev
            elif not active and (bx, by) in doors:
                active = True
            if active != ev["when_set"]:
                continue
            for i in range(4):
                tiles[2 * by + i // 2][2 * bx + i % 2] = squares_of[ev["block_id"] * 4 + i]
        grid = cls(data, tiles)
        grid.doors = {(2 * bx + i, 2 * by + j): ev for (bx, by), ev in doors.items()
                      for i in range(2) for j in range(2)}
        toggles = {t.object: t for t in data.toggles}
        for obj in data.objects:
            toggle = toggles.get(obj.index)
            if toggle and progress.object_hidden(toggle.toggle, toggle.initially_visible):
                continue
            if live is not None:
                if obj.index in live:
                    target = (grid.boulders if obj.sprite == BOULDER_SPRITE
                              else grid.items if obj.item else grid.blocked)
                    target.add(live[obj.index])
                continue
            if obj.sprite == BOULDER_SPRITE:
                grid.boulders.add((obj.x, obj.y))
            elif obj.item:
                grid.items.add((obj.x, obj.y))
            elif obj.movement == "STAY":
                grid.blocked.add((obj.x, obj.y))
        for gate in gates():
            if gate["map"] == name and not gate_open(gate, progress):
                grid.blocked.update(gate_squares(gate))
        return grid

    def tile(self, x: int, y: int) -> int:
        return self.tiles[y][x]


@dataclass(frozen=True, slots=True)
class Square:
    map: str
    x: int
    y: int


@dataclass(frozen=True)
class Path:
    squares: tuple[Square, ...]

    @property
    def maps(self) -> tuple[str, ...]:
        out: list[str] = []
        for sq in self.squares:
            if not out or out[-1] != sq.map:
                out.append(sq.map)
        return tuple(out)

    def __len__(self) -> int:
        return len(self.squares)


class Navigator:
    """Graphe de cases pour une progression donnée (grilles construites à la demande)."""

    def __init__(self, progress: Progress,
                 live_sprites: dict[str, dict[int, tuple[int, int]]] | None = None) -> None:
        self.progress = progress
        self._live = live_sprites or {}
        self._grids: dict[str, MapGrid] = {}
        rules = world_rules()["rules"]
        self._water_tilesets = set(rules["water_tilesets"])
        water = rules["water_tiles"]
        self._water = {
            ts: {t for t in water["tiles"] if ts not in water["not_in_tilesets"].get(f"{t:#04x}", [])}
            for ts in self._water_tilesets
        }
        self._cut = {ts: set(tiles) for ts, tiles in rules["cut_tree_tiles"].items()
                     if isinstance(tiles, list)}
        self._ledges = {(DIRECTIONS[le["direction"]], le["from_tile"], le["ledge_tile"])
                        for le in rules["ledges"]}
        self._ledge_tilesets = set(rules["ledges_only_in"])
        self._pairs = {kind: {(p["tileset"], frozenset(p["tiles"])) for p in pairs}
                       for kind, pairs in rules["tile_pair_collisions"].items()}
        self._passable = {ts: set(info["passable"]) for ts, info in world_rules()["tilesets"].items()}
        self._carpets, self._carpet_rule = rules["warp_carpets"], rules["warp_carpet_rule"]
        self._door_tiles = {ts: set(info["door_tiles"]) for ts, info in world_rules()["tilesets"].items()}
        self._warp_tiles = {ts: set(info["warp_tiles"]) for ts, info in world_rules()["tilesets"].items()}

    @classmethod
    def from_state(cls, state, abilities: Ability | None = None) -> Navigator:
        """Navigateur pour un GameState : progression et PNJ de la carte courante."""
        live = {slot: (x, y) for slot, x, y in state.sprites}
        return cls(Progress.from_state(state, abilities), {MAPS[state.map_id].name: live})

    def grid(self, name: str) -> MapGrid:
        if name not in self._grids:
            self._grids[name] = MapGrid.build(name, self.progress, self._live.get(name))
        return self._grids[name]

    def hidden(self, name: str, obj: MapObject) -> bool:
        """Personnage absent de la carte à ce point de la partie."""
        return any(t.object == obj.index and self.progress.object_hidden(t.toggle, t.initially_visible)
                   for t in load_map(name).toggles)

    # ── Règles d'une case ─────────────────────────────────────────────────────

    def _is_water(self, ts: str, tile: int) -> bool:
        return tile in self._water.get(ts, ())

    def is_water(self, sq: Square) -> bool:
        return self._is_water(self.grid(sq.map).data.tileset, self.grid(sq.map).tile(sq.x, sq.y))

    def enterable(self, grid: MapGrid, x: int, y: int) -> bool:
        """Case où l'on peut se trouver (à pied ou en surfant)."""
        if (x, y) in grid.blocked:
            return False
        if (x, y) in grid.boulders:
            return False
        ts, tile = grid.data.tileset, grid.tile(x, y)
        if tile in self._passable[ts]:
            return True
        if self._is_water(ts, tile):
            return bool(self.progress.abilities & Ability.SURF) and grid.data.name not in CYCLING_ROAD and all(
                self.progress.event(EVENT_IDS[e]) for e in CURRENTS.get(grid.data.name, ()))
        return tile in self._cut.get(ts, ()) and bool(self.progress.abilities & Ability.CUT)

    def passable(self, name: str) -> set[int]:
        return self._passable[load_map(name).tileset]

    def _pair_blocked(self, ts: str, a: int, b: int, on_water: bool) -> bool:
        return (ts, frozenset((a, b))) in self._pairs["water" if on_water else "land"]

    def neighbors(self, sq: Square) -> Iterator[Square]:
        grid = self.grid(sq.map)
        data, ts = grid.data, grid.data.tileset
        if data.spinners and (sq.x, sq.y) in data.spinners:
            # Dalle tournante : le script impose le déplacement jusqu'à la case d'arrivée.
            dx, dy = data.spinners[(sq.x, sq.y)]
            yield Square(sq.map, sq.x + dx, sq.y + dy)
            return
        here = grid.tile(sq.x, sq.y)
        on_water = self._is_water(ts, here)
        for name, (dx, dy) in DIRECTIONS.items():
            nx, ny = sq.x + dx, sq.y + dy
            if name == "up" and sq.map == SLOPE:
                continue
            if not data.in_bounds(nx, ny):
                target = self._across_connection(data, sq, name)
                if target is not None and not (name == "up" and target.map == SLOPE):
                    yield target
                continue
            there = grid.tile(nx, ny)
            if ts in self._ledge_tilesets and ((dx, dy), here, there) in self._ledges:
                lx, ly = nx + dx, ny + dy
                if data.in_bounds(lx, ly) and self.enterable(grid, lx, ly):
                    yield Square(sq.map, lx, ly)
                continue
            if self._pair_blocked(ts, here, there, on_water):
                continue
            if self.enterable(grid, nx, ny):
                if (nx, ny) in holes().get(sq.map, ()):
                    yield holes()[sq.map][nx, ny]
                elif self.immediate_warp(grid, nx, ny):
                    # Poser le pied sur une porte ou un escalier téléporte aussitôt.
                    yield from self.warp_destinations(data, nx, ny)
                else:
                    yield Square(sq.map, nx, ny)
        if self.immediate_warp(grid, sq.x, sq.y) or self.warp_push(grid, sq.x, sq.y):
            yield from self.warp_destinations(data, sq.x, sq.y)

    def immediate_warp(self, grid: MapGrid, x: int, y: int) -> bool:
        """Warp déclenché dès qu'on entre sur la case (tuile de porte ou de warp du
        tileset) ; les autres (tapis au bord d'une carte) demandent d'appuyer vers le bord."""
        return grid.data.warp_at(x, y) is not None and grid.tile(x, y) in self._warp_tiles[grid.data.tileset]

    def warp_push(self, grid: MapGrid, x: int, y: int) -> str | None:
        """Direction qui déclenche le warp (x, y) quand on est dessus : vers le bord de la
        carte, ou vers une tuile de tapis. None : le jeu ne le déclenche jamais (Sylphe
        SARL 1F, case (16, 10), présent dans les données mais inutilisable)."""
        data, rule = grid.data, self._carpet_rule
        if data.warp_at(x, y) is None:
            return None
        if y == data.square_height - 1:
            return "down"
        if y == 0:
            return "up"
        if x == 0:
            return "left"
        if x == data.square_width - 1:
            return "right"
        if data.name in rule["not_in_maps"] or not (
                data.tileset in rule["tilesets"] or data.name in rule["maps"]):
            return None
        for name, (dx, dy) in DIRECTIONS.items():
            tile = grid.tile(x + dx, y + dy)
            carpet = tile == rule["any_direction"][data.name] if data.name in rule["any_direction"] \
                else tile in self._carpets[name]
            if carpet and not self.enterable(grid, x + dx, y + dy):
                return name
        return None

    def warp_destinations(self, data: MapData, x: int, y: int) -> Iterator[Square]:
        warp = data.warp_at(x, y)
        if warp is None:
            return
        if data.elevator is not None:
            yield from self.elevator_exits(data)
        else:
            yield from self._warp_targets(data.name, warp.map, warp.warp, (x, y))

    def elevator_exits(self, data: MapData) -> Iterator[Square]:
        """Sortie d'une cabine : l'étage choisi au panneau (tous, si on peut s'en servir)."""
        if not all(ITEM_IDS[i] in self.progress.items for i in data.elevator.requires_items):
            return
        for floor in data.elevator.floors:
            warps = load_map(floor.map).warps
            if 1 <= floor.warp <= len(warps):
                yield self._arrival(floor.map, warps[floor.warp - 1])

    def _arrival(self, name: str, warp) -> Square:
        """Case où l'on reprend la main : sur une porte, le jeu fait d'abord avancer d'un pas
        vers le bas (PlayerStepOutFromDoor, engine/overworld/auto_movement.asm)."""
        grid = self.grid(name)
        if grid.tile(warp.x, warp.y) in self._door_tiles[grid.data.tileset] \
                and grid.data.in_bounds(warp.x, warp.y + 1) and self.enterable(grid, warp.x, warp.y + 1):
            return Square(name, warp.x, warp.y + 1)
        return Square(name, warp.x, warp.y)

    def _across_connection(self, data: MapData, sq: Square, direction: str) -> Square | None:
        edge = next((e for e, d in EDGE_OF.items() if d == direction), None)
        conn = data.connection(edge)
        if conn is None or conn.map not in map_names():
            return None
        target = load_map(conn.map)
        shift = -2 * conn.offset
        if edge == "north":
            x, y = sq.x + shift, target.square_height - 1
        elif edge == "south":
            x, y = sq.x + shift, 0
        elif edge == "west":
            x, y = target.square_width - 1, sq.y + shift
        else:
            x, y = 0, sq.y + shift
        if not target.in_bounds(x, y) or not self.enterable(self.grid(conn.map), x, y):
            return None
        return Square(conn.map, x, y)

    def _warp_targets(self, source: str, dest: str, warp_no: int,
                      at: tuple[int, int]) -> Iterator[Square]:
        candidates = _last_map_candidates(source, at) if dest == LAST_MAP else [dest]
        for name in candidates:
            if name not in map_names():
                continue
            warps = load_map(name).warps
            if 1 <= warp_no <= len(warps):
                yield self._arrival(name, warps[warp_no - 1])

    # ── Recherche ─────────────────────────────────────────────────────────────

    def entry_squares(self, name: str) -> list[Square]:
        """Points d'entrée d'une carte : ses warps et les cases de bord reliées."""
        grid = self.grid(name)
        data = grid.data
        squares = [Square(name, w.x, w.y) for w in data.warps if self.enterable(grid, w.x, w.y)]
        for conn in data.connections:
            if conn.direction in ("north", "south"):
                y = 0 if conn.direction == "north" else data.square_height - 1
                edge = [(x, y) for x in range(data.square_width)]
            else:
                x = 0 if conn.direction == "west" else data.square_width - 1
                edge = [(x, y) for y in range(data.square_height)]
            squares += [Square(name, x, y) for x, y in edge if self.enterable(grid, x, y)]
        return squares

    def encounter_rate(self, sq: Square) -> int:
        """Chances sur 256 d'y rencontrer un Pokémon sauvage à chaque pas (TryDoWildEncounter)."""
        data = self.grid(sq.map).data
        if data.wild is None:
            return 0
        tile = self.grid(sq.map).tile(sq.x, sq.y)
        if self._is_water(data.tileset, tile):
            return data.wild.water_rate
        grass = tile == world_rules()["tilesets"][data.tileset]["grass_tile"]
        indoor = data.tileset not in (*OUTSIDE_TILESETS, "FOREST")
        return data.wild.grass_rate if grass or indoor else 0

    def reach(self, start: Square, goal) -> tuple[Path | None, Square | None]:
        """Chemin de `start` vers `goal`. S'il faut d'abord inverser les barrières du Manoir,
        le chemin s'arrête au premier interrupteur, renvoyé en second."""
        found = self.search([start], goal)
        switches = puzzle("mansion_switches")
        levers = {Square(*sq) for sq in switches["squares"]}
        if found is not None or self.progress.events is None:
            return found, None
        flipped = Navigator(replace(self.progress, events=self.progress.events
                                    ^ (1 << EVENT_IDS[switches["event"]])), self._live)
        sides = (self, flipped)
        first = (start, 0)
        parents: dict[tuple[Square, int], tuple[Square, int] | None] = {first: None}
        queue = deque([first])
        while queue:
            node = queue.popleft()
            sq, side = node
            if goal(sq):
                trail = [node]
                while parents[trail[-1]] is not None:
                    trail.append(parents[trail[-1]])
                trail.reverse()
                cut = next(i for i, (_, s) in enumerate(trail) if s)
                return Path(tuple(sq for sq, _ in trail[:cut])), trail[cut][0]
            around = [(nxt, side) for nxt in sides[side].neighbors(sq)]
            if sq in levers:
                around.append((sq, 1 - side))
            for nxt in around:
                if nxt not in parents:
                    parents[nxt] = node
                    queue.append(nxt)
        return None, None

    def distances(self, starts: dict[Square, int]) -> dict[Square, int]:
        """Nombre de cases jusqu'à chaque case accessible, sans passer de porte à ouvrir.
        `starts` : cases de départ et leur coût initial (ville atteinte en Vol…)."""
        best = dict(starts)
        order = count()                  # départage les coûts égaux : les cases ne se comparent pas
        heap = [(cost, next(order), sq) for sq, cost in starts.items()]
        heapq.heapify(heap)
        while heap:
            cost, _, sq = heapq.heappop(heap)
            if cost > best[sq]:
                continue
            for nxt in self.neighbors(sq):
                if cost + 1 < best.get(nxt, 1 << 30) and (nxt.x, nxt.y) not in self.grid(nxt.map).doors:
                    best[nxt] = cost + 1
                    heapq.heappush(heap, (cost + 1, next(order), nxt))
        return best

    def push_plan(self, player: Square, boulder: tuple[int, int],
                  target: tuple[int, int]) -> dict[tuple, str] | None:
        """Pousser le rocher `boulder` jusqu'à `target` : direction à presser pour chaque
        (position du joueur, position du rocher) du trajet. Les autres rochers ne bougent
        pas ; pousser avance le rocher d'une case et laisse le joueur en place. Règles :
        TryPushingBoulder et CheckForCollisionWhenPushingBoulder."""
        grid = self.grid(player.map)
        data, ts = grid.data, grid.data.tileset
        solid = grid.blocked | (grid.boulders - {boulder}) | grid.items
        falls = holes().get(player.map, {})

        def free(x: int, y: int) -> bool:
            return data.in_bounds(x, y) and (x, y) not in solid and grid.tile(x, y) in self._passable[ts] \
                and ((x, y) not in grid.doors)

        first = ((player.x, player.y), boulder)
        parents: dict[tuple, tuple | None] = {first: None}
        queue = deque([first])
        while queue:
            node = queue.popleft()
            (x, y), rock = node
            if rock == target:
                plan = {}
                while parents[node] is not None:
                    before, name = parents[node]
                    plan[before] = name
                    node = before
                return plan
            for name, (dx, dy) in DIRECTIONS.items():
                ahead = (x + dx, y + dy)
                if ahead == rock:
                    beyond = (rock[0] + dx, rock[1] + dy)
                    if not free(*beyond) or grid.tile(*beyond) == BOULDER_STAIRS or self._pair_blocked(
                            ts, grid.tile(x, y), grid.tile(*beyond), False):
                        continue
                    nxt = ((x, y), beyond)
                elif free(*ahead) and ahead not in falls and not self.immediate_warp(grid, *ahead) \
                        and not self._pair_blocked(ts, grid.tile(x, y), grid.tile(*ahead), False):
                    nxt = (ahead, rock)
                else:
                    continue
                if nxt not in parents:
                    parents[nxt] = (node, name)
                    queue.append(nxt)
        return None

    def search(self, starts: Iterable[Square], goal) -> Path | None:
        """Plus court chemin (en cases) d'un départ vers une case satisfaisant `goal`."""
        parents: dict[Square, Square | None] = {}
        queue: deque[Square] = deque()
        for sq in starts:
            if sq not in parents:
                parents[sq] = None
                queue.append(sq)
        while queue:
            sq = queue.popleft()
            if goal(sq):
                out = [sq]
                while parents[out[-1]] is not None:
                    out.append(parents[out[-1]])
                return Path(tuple(reversed(out)))
            for nxt in self.neighbors(sq):
                if nxt not in parents:
                    parents[nxt] = sq
                    queue.append(nxt)
        return None


def path(map_a: str, map_b: str, progress: Progress | None = None,
         start: tuple[int, int] | None = None) -> Path | None:
    """Chemin de `map_a` (position `start`, ou ses points d'entrée) à n'importe quelle
    case de `map_b`, compte tenu de la progression (par défaut : jeu terminé)."""
    nav = Navigator(progress or Progress.everything())
    starts = [Square(map_a, *start)] if start else nav.entry_squares(map_a)
    return nav.search(starts, lambda sq: sq.map == map_b)
