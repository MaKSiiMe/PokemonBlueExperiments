"""NavigationSkill (baseline scriptée) : plus court chemin sur les grilles de la Phase 2.

Objectif (`Goal("navigate", …)`) :
    map       carte d'arrivée (ou `maps` : plusieurs cartes, la plus proche gagne)
    squares   cases visées dans cette carte (défaut : n'importe laquelle)
    object    nom d'objet (PNJ, panneau…) à aborder : on vise les cases voisines, ou la
              case située de l'autre côté d'un comptoir, en regardant l'objet
    face      direction à regarder une fois arrivé
    targets   variante : liste de [x, y, face] (une direction par case)
    interact  presser A une fois arrivé et orienté

Le chemin est recalculé quand le joueur n'est plus dessus (warp, combat, script). Une
case qui ne se libère pas (PNJ en travers) est contournée temporairement ; un arbre à
couper ou de l'eau sur le chemin est signalé dans `needs_field_move` (l'orchestrateur
lance alors le skill de capacité de terrain).

Portes à ouvrir en chemin (`MapGrid.doors`) : A devant avec la Carte Magnétique ; sinon un
détour (`Detour`) vers la machine à quiz, l'interrupteur du Manoir ou le rocher à pousser.
"""

from __future__ import annotations

from dataclasses import dataclass

from pokeblue.emulator.core import LONG
from pokeblue.knowledge.gen1_data import EVENT_IDS, ITEM_IDS, MAPS
from pokeblue.knowledge.maps import load_map, world_rules
from pokeblue.knowledge.navigation import (
    DIRECTIONS,
    OUTSIDE_TILESETS,
    Navigator,
    Path,
    Square,
    bike_allowed,
    can_fly,
    fly_towns,
    gate_open,
    gate_squares,
    gates,
    holes,
)
from pokeblue.knowledge.puzzles import puzzle
from pokeblue.skills.base import BaseSkill, Button, Goal
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import GameState
from pokeblue.state.mode_detector import Mode, detect_mode
from pokeblue.state.screen import Screen

BIKING = 1                           # wWalkBikeSurfState
FACING = {
    "down": sym.SPRITE_FACING_DOWN, "up": sym.SPRITE_FACING_UP,
    "left": sym.SPRITE_FACING_LEFT, "right": sym.SPRITE_FACING_RIGHT,
}
# Tuile de l'écran devant le joueur selon sa direction (_GetTileAndCoordsInFrontOfPlayer,
# engine/overworld/player_state.asm) : c'est celle que testent Coupe et les collisions.
TILE_IN_FRONT = {"down": (8, 11), "up": (8, 7), "left": (6, 9), "right": (10, 9)}
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
STUCK_LIMIT = 3          # pas sans bouger avant de contourner la case suivante
TEMP_BLOCK_STEPS = 40    # durée d'un contournement
WARP_STUCK_LIMIT = 2     # pressions sans effet sur un warp avant d'en sortir
ELEVATOR_WAIT = 12       # actions laissées à la cabine qui tremble (ShakeElevator)
NO_PATH_PATIENCE = 30    # replanifications sans chemin avant l'échec (PNJ de passage…)


STRENGTH_ACTIVE = 1 << sym.BIT_STRENGTH_ACTIVE


@dataclass(frozen=True)
class Detour:
    """Mécanisme à actionner avant de poursuivre : `square` d'où appuyer sur A vers le haut
    et réponse à donner, ou rocher à pousser (entrée `boulders` de puzzles.yaml)."""

    square: Square | None = None
    answer: str | None = None
    boulder: dict | None = None


def here_square(state: GameState) -> Square:
    return Square(MAPS[state.map_id].name, state.x, state.y)


def direction_between(a: Square, b: Square) -> str | None:
    """Direction d'un pas (ou d'un saut de corniche) dans une même carte."""
    dx, dy = b.x - a.x, b.y - a.y
    if dx and not dy:
        return "right" if dx > 0 else "left"
    if dy and not dx:
        return "down" if dy > 0 else "up"
    return None


def live_tile_ahead(state: GameState, direction: str) -> int:
    """Tuile réellement affichée sur la case voisine (un arbre coupé a disparu de
    l'écran mais pas des données de la carte)."""
    x, y = TILE_IN_FRONT[direction]
    return Screen(state.tilemap).tile(x, y)


def facing_squares(nav: Navigator, map_name: str, ox: int, oy: int) -> dict[Square, str]:
    """Cases d'où l'on peut parler à ce qui occupe (ox, oy), avec la direction à
    regarder : cases voisines, ou de l'autre côté d'un comptoir."""
    data = load_map(map_name)
    grid = nav.grid(map_name)
    counters = set(world_rules()["tilesets"][data.tileset]["counter_tiles"])
    targets = {}
    for name, (dx, dy) in DIRECTIONS.items():
        facing = OPPOSITE[name]
        x, y = ox + dx, oy + dy
        if data.in_bounds(x, y) and nav.enterable(grid, x, y):
            targets[Square(map_name, x, y)] = facing
        elif data.in_bounds(x, y) and grid.tile(x, y) in counters:
            x2, y2 = x + dx, y + dy                  # parler par-dessus un comptoir
            if data.in_bounds(x2, y2) and nav.enterable(grid, x2, y2):
                targets[Square(map_name, x2, y2)] = facing
    return targets


# Aides au trajet : gain minimal, en cases, pour compenser les menus et l'animation.
FLY_GAIN = 70
FLY_COST = 40                        # actions d'un Vol : menus, carte, atterrissage
BIKE_MIN = 24                        # cases à faire à vélo avant de devoir en descendre
REPELS = ("MAX_REPEL", "SUPER_REPEL", "REPEL")
REPEL_ENCOUNTERS = 0.8               # rencontres attendues sur le trajet pour en utiliser un
REPEL_HORIZON = 200                  # cases du trajet regardées


class NavigationSkill(BaseSkill):
    """Voir le docstring du module. `needs_field_move` : capacité de terrain ou objet
    demandé (l'orchestrateur le lance puis appelle `field_move_done`) ; `fly_town` : ville
    visée par Vol. `use_repel` : l'orchestrateur ne cherche pas de combats."""

    name = "navigation"
    budget_steps = 1500
    needs_field_move: str | None = None
    fly_town: str | None = None
    use_repel = False
    menu_choice: str | None = None

    def start(self, goal: Goal, state: GameState) -> None:
        super().start(goal, state)
        self.path: Path | None = None
        self.last_square: Square | None = None
        self.last_button: Button | None = None
        self.stuck = 0
        self.temp_blocked: dict[Square, int] = {}
        self.aids_tried: set[tuple[str, str]] = set()     # (aide, carte) déjà demandées
        self.interacted = False
        self.needs_field_move: str | None = None
        self.targets: dict[Square, str | None] = {}
        self.no_path = 0
        self.detour: Detour | None = None
        self.push: dict[tuple, str] = {}           # plan de poussée (Navigator.push_plan)
        self.menu_choice: str | None = None       # option à prendre dans le menu ouvert
        self.elevator_choice: str | None = None   # étage demandé au panneau de la cabine
        self.wait = 0                              # actions à laisser passer (cabine qui tremble)

    # ── Cibles ────────────────────────────────────────────────────────────────

    def _compute_targets(self, state: GameState, nav: Navigator) -> dict[Square, str | None]:
        goal = self.goal
        if goal.get("maps"):
            return {sq: None for name in goal["maps"] for sq in self._all_squares(name)}
        target_map = goal["map"]
        if goal.get("object"):
            return self._object_targets(state, nav, target_map, goal["object"])
        if goal.get("targets"):
            return {Square(target_map, x, y): face for x, y, face in goal["targets"]}
        squares = goal.get("squares")
        face = goal.get("face")
        if squares:
            return {Square(target_map, x, y): face for x, y in squares}
        return dict.fromkeys(self._all_squares(target_map), face)

    @staticmethod
    def _all_squares(name: str) -> list[Square]:
        data = load_map(name)
        return [Square(name, x, y) for y in range(data.square_height) for x in range(data.square_width)]

    def _object_targets(self, state, nav, map_name, object_name) -> dict[Square, str | None]:
        data = load_map(map_name)
        obj = next((o for o in data.objects if o.name == object_name), None)
        if obj is None:
            self.fail(f"objet inconnu {object_name} dans {map_name}")
            return {}
        ox, oy = obj.x, obj.y
        if MAPS[state.map_id].name == map_name:       # position courante si la carte est chargée
            ox, oy = next(((x, y) for slot, x, y in state.sprites if slot == obj.index), (ox, oy))
        return facing_squares(nav, map_name, ox, oy)

    # ── Planification ─────────────────────────────────────────────────────────

    def _navigator(self, state: GameState) -> Navigator:
        nav = Navigator.from_state(state, self.goal.get("abilities"))
        for sq in self.temp_blocked:
            nav.grid(sq.map).blocked.add((sq.x, sq.y))
        return nav

    def _replan(self, state: GameState) -> None:
        nav = self._navigator(state)
        self._nav = nav
        self.targets = self._detour_targets(state, nav) or self._compute_targets(state, nav)
        if not self.targets:
            self.path = None
            return
        if self.goal.get("squares"):
            # Une case de déclenchement explicite peut être fermée par un verrou de
            # script (gates.yaml) : y aller est justement le moyen de le lever.
            gated = {(sq.map, x, y) for g in gates() if not gate_open(g, nav.progress)
                     for x, y in gate_squares(g) for sq in [Square(g["map"], x, y)]}
            for sq in self.targets:
                if (sq.map, sq.x, sq.y) in gated:
                    nav.grid(sq.map).blocked.discard((sq.x, sq.y))
        self.path, lever = nav.reach(here_square(state), lambda sq: sq in self.targets)
        if self.path is not None and lever is None and self.detour is None:
            self.path = self._without_boulders(here_square(state), nav) or self.path
        if lever is not None:
            self.detour = Detour(square=lever, answer="YES")
            self.targets = {lever: "up"}

    def _without_boulders(self, here: Square, nav: Navigator) -> Path | None:
        """Autre chemin si le plus court traverse une barrière à rocher : la rouvrir est long,
        et impossible depuis l'autre côté."""
        shut = [sq for sq in self.path.squares if (sq.x, sq.y) in nav.grid(sq.map).doors
                and nav.grid(sq.map).doors[(sq.x, sq.y)].get("solvable_with") == "STRENGTH"]
        if not shut:
            return None
        closed = {name: [sq for sq, door in nav.grid(name).doors.items()
                         if door.get("solvable_with") == "STRENGTH"]
                  for name in {rock["map"] for rock in puzzle("boulders")}}
        for name, squares in closed.items():
            nav.grid(name).blocked.update(squares)
        path = nav.search([here], lambda sq: sq in self.targets)
        for name, squares in closed.items():
            nav.grid(name).blocked.difference_update(squares)
        return path

    def _detour_targets(self, state: GameState, nav: Navigator) -> dict[Square, str | None]:
        """Cases du détour en cours ({} : aucun, ou il n'a plus lieu d'être)."""
        if self.detour is None:
            return {}
        if self.detour.square is not None:
            return {self.detour.square: "up"}
        rock = self.detour.boulder
        if state.flag(EVENT_IDS[rock["event"]]):
            self.detour = None
            return {}
        # Les barrières que ce rocher doit ouvrir (ou qui attendent sa chute) restent fermées.
        waiting = {r["event"] for r in puzzle("boulders") if rock["event"] in (r["event"], r.get("after"))}
        for name in {r["map"] for r in puzzle("boulders")}:
            grid = nav.grid(name)
            grid.blocked.update(sq for sq, door in grid.doors.items() if door["event"] in waiting)
        grid = nav.grid(rock["map"])
        around = {(b, Square(rock["map"], b[0] + dx, b[1] + dy)) for b in grid.boulders
                  for dx, dy in DIRECTIONS.values() if grid.data.in_bounds(b[0] + dx, b[1] + dy)
                  and nav.enterable(grid, b[0] + dx, b[1] + dy)}
        return {sq: None for b, sq in around if nav.push_plan(sq, b, tuple(rock["target"]))}

    # ── Action ────────────────────────────────────────────────────────────────

    def _act(self, state: GameState) -> Button | None:
        if detect_mode(state) is not Mode.OVERWORLD or state.scripted:
            self.last_button = None           # scène scriptée : le jeu déplace le joueur
            return None
        if self.wait > 0:
            self.wait -= 1
            self.last_button = None
            return None
        here = here_square(state)
        if not load_map(here.map).in_bounds(here.x, here.y):
            return None                       # changement de carte en cours
        self._age_temp_blocks()
        if self.detour is not None and self.detour.boulder and here.map == self.detour.boulder["map"]:
            button = self._push(state, here)
            if button is not None or self.needs_field_move:
                return button
        if self.last_button in DIRECTIONS and here == self.last_square:
            self.stuck += 1
        else:
            self.stuck = 0
        if here != self.last_square:
            self.no_path = 0
        self.last_square = here

        if self.stuck >= WARP_STUCK_LIMIT and self.path and here in self.path.squares:
            nxt = self.path.squares[self.path.squares.index(here) + 1]
            if nxt.map != here.map:
                # Un warp sur lequel on vient d'arriver ne se reprend qu'après en être
                # sorti (BIT_STANDING_ON_WARP) : un pas de côté, puis on revient.
                self.stuck = 0
                self.last_button = self._step_off(here)
                return self.last_button

        if self.path is None or here not in self.path.squares or self.stuck >= STUCK_LIMIT:
            if self.stuck >= STUCK_LIMIT:
                self._block_next(here)
                self.stuck = 0
            self._replan(state)
            if self.path is None and self.temp_blocked:
                # La case jugée bloquée est le seul passage : un pas refusé juste après un
                # combat, le plus souvent. On réessaie, sans attendre qu'elle se libère.
                self.temp_blocked.clear()
                self.no_path += STUCK_LIMIT
                self._replan(state)
            if self.path is None:
                self.no_path += 1
                if self.no_path >= NO_PATH_PATIENCE and self.failure is None:
                    self.fail(f"aucun chemin vers {self.goal.get('map') or self.goal.get('maps')}")
                return None

        if here in self.targets:
            return self._arrive(state, self.targets[here])

        if self._travel_aid(state, here):
            self.last_button = None
            return None
        squares = self.path.squares
        nxt = squares[squares.index(here) + 1]
        if nxt.map == here.map and (nxt.x, nxt.y) in self._nav.grid(here.map).doors:
            direction = direction_between(here, nxt)
            if live_tile_ahead(state, direction) not in self._nav.passable(here.map):
                return self._open_door(state, self._nav.grid(here.map).doors[nxt.x, nxt.y], direction)
        elevator = load_map(here.map).elevator
        if elevator is None:
            self.elevator_choice = None
        else:
            exit_map = next((sq.map for sq in squares[squares.index(here):] if sq.map != here.map), None)
            if exit_map and self.elevator_choice != exit_map:
                return self._use_panel(state, here, elevator, exit_map)
        button = self._step_button(state, here, nxt)
        self.last_button = button
        if state.walk_bike_surf == BIKING and button in DIRECTIONS and self._straight(here, button):
            return button + LONG
        return button

    # ── Aides au trajet : Vol, vélo, Repousse ─────────────────────────────────

    def _straight(self, here: Square, direction: str) -> bool:
        """Les deux prochaines cases sont dans la même direction, sur cette carte."""
        i = self.path.squares.index(here)
        ahead = self.path.squares[i:i + 3]
        grid = self._nav.grid(here.map)
        dx, dy = DIRECTIONS[direction]
        return len(ahead) == 3 and all(
            sq == Square(here.map, here.x + dx * n, here.y + dy * n)
            and (sq.x, sq.y) not in grid.doors and (sq.x, sq.y) not in grid.items
            for n, sq in enumerate(ahead))

    def _travel_aid(self, state: GameState, here: Square) -> bool:
        ahead = self.path.squares[self.path.squares.index(here):]
        for aid, useful in (("FLY", self._fly_helps), ("BICYCLE", self._bike_helps)):
            if (aid, here.map) not in self.aids_tried and useful(state, here, ahead):
                self.aids_tried.add((aid, here.map))
                self.needs_field_move = aid
                return True
        if self.use_repel and not state.repel_steps:
            item = next((i for i in REPELS if state.item_count(ITEM_IDS[i])), None)
            if item and self._repel_helps(state, ahead):
                self.needs_field_move = item
                return True
        return False

    def _fly_helps(self, state: GameState, here: Square, ahead) -> bool:
        if len(ahead) <= FLY_GAIN or load_map(here.map).tileset not in OUTSIDE_TILESETS or not can_fly(state):
            return False
        self.aids_tried.add(("FLY", here.map))         # une seule recherche par carte
        towns = fly_towns(state)
        goal = ahead[-1]                  # la cible, ou l'interrupteur à actionner d'abord
        path = self._nav.search(list(towns), lambda sq: sq == goal)
        if path is None or len(ahead) - len(path) < FLY_GAIN:
            return False
        self.fly_town = towns[path.squares[0]]
        return True

    @staticmethod
    def _bike_helps(state: GameState, here: Square, ahead) -> bool:
        if state.walk_bike_surf or not state.item_count(ITEM_IDS["BICYCLE"]) or not bike_allowed(here.map):
            return False
        nav = Navigator.from_state(state)
        return len(ahead) > BIKE_MIN and all(
            bike_allowed(sq.map) and not nav.is_water(sq) for sq in ahead[:BIKE_MIN])

    def _repel_helps(self, state: GameState, ahead) -> bool:
        """Repousse écarte les sauvages de niveau inférieur à celui du premier Pokémon."""
        lead = state.party[0].level if state.party else 0
        risk = 0.0
        for sq in ahead[:REPEL_HORIZON]:
            rate = self._nav.encounter_rate(sq)
            if rate and max((lv for lv, _ in load_map(sq.map).wild.grass), default=0) < lead:
                risk += rate / 256
                if risk >= REPEL_ENCOUNTERS:
                    return True
        return False

    def _open_door(self, state: GameState, door: dict, direction: str) -> Button | None:
        self.last_button = None
        if door.get("key"):
            return direction if state.facing != FACING[direction] else "a"
        if door.get("quiz"):
            self.detour = Detour(square=Square(door["map"], *door["quiz"]["square"]),
                                 answer=door["quiz"]["answer"])
        else:
            rocks = {rock["event"]: rock for rock in puzzle("boulders")}
            rock = rocks[door["event"]]
            if rock.get("after") and not state.flag(EVENT_IDS[rock["after"]]):
                rock = rocks[rock["after"]]
            self.detour = Detour(boulder=rock)
        self.path = None
        return None

    def _push(self, state: GameState, here: Square) -> Button | None:
        """Prochaine direction du plan de poussée ; None : rocher hors d'atteinte d'ici."""
        rock = self.detour.boulder
        if state.flag(EVENT_IDS[rock["event"]]):
            self.detour = self.path = None        # la barrière s'ouvre : reprendre la route
            return None
        nav = Navigator.from_state(state)
        boulders = nav.grid(here.map).boulders
        step = next((self.push[(here.x, here.y), b] for b in sorted(boulders)
                     if ((here.x, here.y), b) in self.push), None)
        if step is None:
            plans = [p for b in sorted(boulders)
                     if (p := nav.push_plan(here, b, tuple(rock["target"])))]
            if not plans:
                return None
            self.push = min(plans, key=len)
            step = next(self.push[(here.x, here.y), b] for b in sorted(boulders)
                        if ((here.x, here.y), b) in self.push)
        self.last_button = None                   # pousser ne déplace pas : pas un blocage
        if not state.status_flags1 & STRENGTH_ACTIVE:
            self.needs_field_move = "STRENGTH"
            return None
        return step

    def _use_panel(self, state: GameState, here: Square, elevator, floor_map: str) -> Button | None:
        """Choisir l'étage `floor_map` au panneau de la cabine avant d'en sortir."""
        grid = self._nav.grid(here.map)
        targets = {sq: face for sq, face in facing_squares(self._nav, here.map, *elevator.panel).items()
                   if not self._nav.immediate_warp(grid, sq.x, sq.y)}
        if here not in targets:
            step = self._first_step_within_map(here, targets)
            if step is None:
                return None
            self.last_button = direction_between(here, step)
            return self.last_button
        face = targets[here]
        self.last_button = None
        if state.facing != FACING[face]:
            return face
        self.menu_choice = next(f.label for f in elevator.floors if f.map == floor_map)
        self.elevator_choice = floor_map
        self.wait = ELEVATOR_WAIT
        return "a"

    def _first_step_within_map(self, start: Square, targets) -> Square | None:
        """Premier pas d'un plus court chemin vers `targets` sans quitter la carte."""
        parents = {start: None}
        queue = [start]
        for sq in queue:
            if sq in targets:
                while parents[sq] != start:
                    sq = parents[sq]
                return sq
            for nxt in self._nav.neighbors(sq):
                if nxt.map == start.map and nxt not in parents:
                    parents[nxt] = sq
                    queue.append(nxt)
        return None

    def _arrive(self, state: GameState, face: str | None) -> Button | None:
        if face and state.facing != FACING[face]:
            self.last_button = None          # se tourner ne déplace pas : pas un blocage
            return face
        if self.detour is not None:
            if self.detour.square is None:        # au pied du rocher, mais sans solution
                self.fail(f"rocher de {here_square(state).map} : pas de poussée possible")
                return None
            self.menu_choice, self.detour, self.path = self.detour.answer, None, None
            self.last_button = None
            return "a"
        if self.goal.get("interact") and not self.interacted:
            self.interacted = True
            return "a"
        self.done = True
        return None

    def _step_button(self, state: GameState, here: Square, nxt: Square) -> Button | None:
        jump = self._jump_direction(here, nxt)
        if jump:
            return jump
        if nxt.map == here.map and abs(nxt.x - here.x) + abs(nxt.y - here.y) > 1 \
                and load_map(here.map).warp_at(here.x, here.y):
            return self._step_off(here)      # dalle d'où l'on arrive : en sortir pour la reprendre
        if nxt.map == here.map:
            grid = self._nav.grid(here.map)
            ts = grid.data.tileset
            tile = grid.tile(nxt.x, nxt.y)
            direction = direction_between(here, nxt)
            if (nxt.x, nxt.y) in grid.items and any((s.x, s.y) == (nxt.x, nxt.y)
                                                    for s in state.visible_sprites):
                # Objet au sol sur le chemin : le ramasser (face + A) pour passer. Ramassé,
                # il reste dans `state.sprites` : seul l'affichage dit qu'il a disparu.
                if state.facing != FACING[direction]:
                    return direction
                return "a"
            if abs(nxt.x - here.x) + abs(nxt.y - here.y) == 1:
                if tile in self._nav._cut.get(ts, ()) and tile not in self._nav._passable[ts] \
                        and live_tile_ahead(state, direction) == tile:   # pas déjà coupé
                    return self._field_move(state, "CUT", direction)
                here_tile = grid.tile(here.x, here.y)
                if self._nav._is_water(ts, tile) and not self._nav._is_water(ts, here_tile) \
                        and state.walk_bike_surf != 2:
                    return self._field_move(state, "SURF", direction)
            return direction
        data = load_map(here.map)
        grid = self._nav.grid(here.map)
        if data.warp_at(here.x, here.y):
            return self._nav.warp_push(grid, here.x, here.y) or (
                self.last_button if self.last_button in DIRECTIONS else "down")
        if here.y == 0:
            direction = "up"
        elif here.y == data.square_height - 1:
            direction = "down"
        else:
            direction = "left" if here.x == 0 else "right"
        there = self._nav.grid(nxt.map)
        if self._nav._is_water(there.data.tileset, there.tile(nxt.x, nxt.y)) and state.walk_bike_surf != 2 \
                and not self._nav._is_water(data.tileset, grid.tile(here.x, here.y)):
            return self._field_move(state, "SURF", direction)     # la rive est au bord de la carte
        return direction

    def _jump_direction(self, here: Square, nxt: Square) -> str | None:
        """Direction de la porte, de l'escalier, de la dalle de téléportation (même carte,
        arène de Safrania) ou du trou voisin qui mène à `nxt`."""
        if nxt.map == here.map and abs(nxt.x - here.x) + abs(nxt.y - here.y) == 1:
            return None
        data = load_map(here.map)
        grid = self._nav.grid(here.map)
        for name, (dx, dy) in DIRECTIONS.items():
            x, y = here.x + dx, here.y + dy
            if holes().get(here.map, {}).get((x, y)) == nxt:
                return name
            if data.in_bounds(x, y) and self._nav.immediate_warp(grid, x, y) \
                    and nxt in set(self._nav.warp_destinations(data, x, y)):
                return name
        return None

    def field_move_done(self) -> None:
        self.needs_field_move = None
        self.path = None                         # replanifier : l'obstacle a disparu

    def _step_off(self, here: Square) -> Button | None:
        for sq in self._nav.neighbors(here):
            if sq.map == here.map:
                return direction_between(here, sq)
        return None

    def _field_move(self, state: GameState, move: str, direction: str) -> Button | None:
        if state.facing != FACING[direction]:
            return direction                     # d'abord faire face à l'obstacle
        self.needs_field_move = move
        return None

    def _block_next(self, here: Square) -> None:
        if self.path and here in self.path.squares:
            i = self.path.squares.index(here)
            if i + 1 < len(self.path.squares) and self.path.squares[i + 1].map == here.map:
                self.temp_blocked[self.path.squares[i + 1]] = TEMP_BLOCK_STEPS

    def _age_temp_blocks(self) -> None:
        for sq in list(self.temp_blocked):
            self.temp_blocked[sq] -= 1
            if self.temp_blocked[sq] <= 0:
                del self.temp_blocked[sq]
                self.path = None


class Navigating:
    """Pour un skill composite qui se déplace avec un NavigationSkill `self.nav` :
    relaie ses demandes de capacité de terrain à l'orchestrateur."""

    nav: NavigationSkill

    @property
    def fly_town(self) -> str | None:
        return getattr(self, "nav", None) and self.nav.fly_town

    @property
    def needs_field_move(self) -> str | None:
        return getattr(self, "nav", None) and self.nav.needs_field_move

    @property
    def menu_choice(self) -> str | None:
        return getattr(self, "nav", None) and self.nav.menu_choice

    def field_move_done(self) -> None:
        self.nav.field_move_done()
