"""Skills composites hors combat : soin au Centre Pokémon, entraînement dans l'herbe ou en grotte.

Ils s'appuient sur NavigationSkill pour les déplacements et sur la politique de
dialogue pour les textes (`handles_menus = True` : l'orchestrateur leur laisse les
menus et dialogues qu'ils provoquent).
"""

from __future__ import annotations

from functools import cache

from pokeblue.knowledge.gen1_data import EVENT_IDS, MAPS
from pokeblue.knowledge.maps import load_map, map_names, world_rules
from pokeblue.knowledge.navigation import DIRECTIONS, Navigator, Square, holes
from pokeblue.skills.base import BaseSkill, Button, Goal, SkillStatus
from pokeblue.skills.dialog import dialog_button
from pokeblue.skills.navigation import Navigating, NavigationSkill, facing_squares, here_square
from pokeblue.state.game_state import GameState
from pokeblue.state.mode_detector import Mode, detect_mode

NURSE_SPRITE = "SPRITE_NURSE"
# Infirmières qui ne soignent plus après un événement (scripts/SilphCo9F.asm).
NURSE_UNTIL = {"SILPH_CO_9F": EVENT_IDS["EVENT_BEAT_SILPH_CO_GIOVANNI"]}


@cache
def nurse_maps() -> dict[str, str]:
    """Cartes avec une infirmière → nom de l'objet infirmière."""
    out = {}
    for name in map_names():
        nurse = next((o for o in load_map(name).objects if o.sprite == NURSE_SPRITE), None)
        if nurse is not None:
            out[name] = nurse.name
    return out


def open_nurses(state: GameState) -> dict[str, str]:
    """`nurse_maps` sans les infirmières qui ne soignent plus."""
    return {name: nurse for name, nurse in nurse_maps().items()
            if name not in NURSE_UNTIL or not state.flag(NURSE_UNTIL[name])}


def nurse_squares(state: GameState, nav: Navigator) -> set[Square]:
    """Cases d'où parler à une infirmière. Être sur sa carte ne suffit pas : au 9F de
    Sylphe SARL, elle est derrière des portes à Carte Magnétique."""
    return {sq for name, nurse in open_nurses(state).items()
            for obj in load_map(name).objects if obj.name == nurse
            for sq in facing_squares(nav, name, obj.x, obj.y)}


def nearest_nurse(state: GameState) -> str | None:
    """Carte de l'infirmière la plus proche à qui l'on peut parler (None : aucune sans
    passer d'abord par un interrupteur du Manoir)."""
    nav = Navigator.from_state(state)
    squares = nurse_squares(state, nav)
    path, lever = nav.reach(here_square(state), lambda sq: sq in squares)
    return path.squares[-1].map if path and lever is None else None


def fully_healed(state: GameState) -> bool:
    return all(mon.hp == mon.max_hp and not mon.status for mon in state.party) and all(
        pp > 0 for mon in state.party for move, pp in zip(mon.moves, mon.pp, strict=True) if move)


class HealSkill(Navigating, BaseSkill):
    """Aller au Centre Pokémon le plus proche et faire soigner l'équipe."""

    name = "heal"
    budget_steps = 1500
    handles_menus = True

    def start(self, goal: Goal, state: GameState) -> None:
        super().start(goal, state)
        self.nav = NavigationSkill()
        self.nav_goal: Goal | None = None
        self.nurse_map: str | None = None
        self.searched_from: str | None = None
        self.talked = False

    def _navigate(self, goal: Goal, state: GameState) -> Button | None:
        if self.nav_goal != goal:
            self.nav_goal = goal
            self.nav.start(goal, state)
        button = self.nav.act(state)
        if self.nav.status(state) in (SkillStatus.FAILURE, SkillStatus.TIMEOUT):
            self.fail(f"navigation : {self.nav.failure or 'timeout'}")
        return button

    def _act(self, state: GameState) -> Button | None:
        mode = detect_mode(state)
        if mode is not Mode.OVERWORLD:
            return dialog_button(state, choose=self.menu_choice)   # SOIGNER, étage d'ascenseur
        if self.talked:
            self.done = True
            return None
        here = MAPS[state.map_id].name
        nurses = open_nurses(state)
        if self.nurse_map is None and here != self.searched_from:
            self.nurse_map, self.searched_from = nearest_nurse(state), here
        if self.nurse_map is None:
            return self._navigate(Goal("navigate", {"maps": sorted(nurses)}), state)
        button = self._navigate(Goal("navigate", {"map": self.nurse_map, "object": nurses[self.nurse_map],
                                                   "interact": True}), state)
        if self.nav.interacted:
            self.talked = True
        return button

    def _succeeded(self, state: GameState) -> bool:
        return self.talked and fully_healed(state) and detect_mode(state) is Mode.OVERWORLD


def grass_squares(map_name: str) -> list[tuple[int, int]]:
    data = load_map(map_name)
    grass = world_rules()["tilesets"][data.tileset]["grass_tile"]
    if grass is None or data.wild is None or not data.wild.grass_rate:
        return []
    return [(x, y) for y in range(data.square_height) for x in range(data.square_width)
            if data.tile(x, y) == grass]


def cave_squares(state: GameState, map_name: str) -> list[tuple[int, int]]:
    """Cases d'une grotte où marcher suffit pour rencontrer des Pokémon : sans herbe, tout
    le sol compte (TryDoWildEncounter). Limité aux grottes : la Tour a ses spectres, le
    Manoir ses barrières."""
    data = load_map(map_name)
    if data.tileset != "CAVERN" or data.wild is None or not data.wild.grass_rate:
        return []
    nav = Navigator.from_state(state)
    grid, floor = nav.grid(map_name), nav.passable(map_name)
    exits = {(w.x, w.y) for w in data.warps} | set(holes().get(map_name, ()))
    return [(x, y) for y in range(data.square_height) for x in range(data.square_width)
            if (x, y) not in exits and data.tile(x, y) in floor and nav.enterable(grid, x, y)]


PACES_PER_PAUSE = 40


class TrainSkill(Navigating, BaseSkill):
    """Arpenter l'herbe (ou le sol d'une grotte) d'une carte jusqu'à ce que l'équipe atteigne `until_level`.

    Objectif : map, until_level, min_hp (fraction de PV de l'équipe sous laquelle on
    rend la main pour aller se soigner). Les combats sont menés par BattleSkill.
    """

    name = "train"
    budget_steps = 6000
    handles_menus = False

    def start(self, goal: Goal, state: GameState) -> None:
        super().start(goal, state)
        self.nav = NavigationSkill()
        self.nav_started = False
        self.squares = set(grass_squares(goal["map"]) or cave_squares(state, goal["map"]))
        self.graph = Navigator.from_state(state)
        if not self.squares:
            self.fail(f"pas de Pokémon sauvages à pied sur {goal['map']}")
        self.toggle = self.paces = 0

    def _act(self, state: GameState) -> Button | None:
        if detect_mode(state) is not Mode.OVERWORLD or state.scripted:
            return None
        here = here_square(state)
        if here.map == self.goal["map"] and (here.x, here.y) in self.squares:
            self.nav_started = False
            return self._pace(here)
        if not self.nav_started:
            self.nav.start(Goal("navigate", {"map": self.goal["map"], "squares": sorted(self.squares)}), state)
            self.nav_started = True
        button = self.nav.act(state)
        if self.nav.status(state) is SkillStatus.FAILURE:
            self.fail(f"navigation : {self.nav.failure}")
        elif self.nav.status(state) is not SkillStatus.RUNNING:
            self.nav_started = False
        return button

    def _pace(self, here) -> Button:
        """Aller-retour entre deux cases voisines (sans buter contre un dénivelé de grotte).
        Une pause de temps en temps : un rythme parfaitement régulier peut se caler sur le
        générateur aléatoire du jeu et ne plus déclencher aucune rencontre."""
        self.paces += 1
        if self.paces % PACES_PER_PAUSE == 0:
            return None
        self.toggle ^= 1
        around = set(self.graph.neighbors(here))
        options = [d for d, (dx, dy) in DIRECTIONS.items() if (here.x + dx, here.y + dy) in self.squares
                   and Square(here.map, here.x + dx, here.y + dy) in around]
        if not options:
            return "up"
        return options[self.toggle % len(options)]

    def _succeeded(self, state: GameState) -> bool:
        if state.battle is not None:
            return False
        if max((m.level for m in state.party), default=0) >= self.goal["until_level"]:
            return True
        return state.party_hp < self.goal.get("min_hp", 0.4) * state.party_max_hp
