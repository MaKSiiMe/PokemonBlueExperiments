"""Énigmes scriptées : les poubelles de l'arène de Carmin.

Résolution « de joueur informé » : on fouille les poubelles jusqu'au 1er interrupteur
(EVENT_1ST_LOCK_OPENED), puis on ne teste que ses voisines possibles (table
GymTrashCans de pokered, voir puzzles.yaml). Un échec remet les interrupteurs à zéro
et place le 1er dans une poubelle d'indice pair. Les index tirés au sort
(wFirstLockTrashCanIndex…) ne sont jamais lus : l'agent n'a que ce qu'un joueur voit.
"""

from __future__ import annotations

from pokeblue.knowledge.gen1_data import EVENT_IDS, MAP_IDS
from pokeblue.knowledge.navigation import DIRECTIONS, Navigator
from pokeblue.knowledge.puzzles import puzzle
from pokeblue.skills.base import BaseSkill, Button, Goal, SkillStatus
from pokeblue.skills.dialog import dialog_button
from pokeblue.skills.navigation import FACING, Navigating, NavigationSkill, facing_squares
from pokeblue.state.game_state import GameState
from pokeblue.state.mode_detector import Mode, detect_mode

FIRST_LOCK = EVENT_IDS["EVENT_1ST_LOCK_OPENED"]
SECOND_LOCK = EVENT_IDS["EVENT_2ND_LOCK_OPENED"]
AHEAD = {FACING[name]: step for name, step in DIRECTIONS.items()}   # case devant le joueur


class TrashCanMemory:
    """Ce qu'un joueur retient en fouillant les poubelles : lesquelles sont écartées, où
    était le 1er interrupteur. Tout est déduit de l'écran (un dialogue s'ouvre face à une
    poubelle) et des drapeaux d'événement, quel que soit celui qui tient la manette : le
    professeur et l'élève partagent donc la même mémoire. `update` se rappelle à volonté
    sur un même état."""

    def __init__(self) -> None:
        self.data = puzzle("vermilion_trash_cans")
        self.map_id = MAP_IDS[self.data["map"]]
        self.index = {tuple(can): i for i, can in enumerate(self.data["cans"])}
        self.tried: set[int] = set()
        self.first: int | None = None        # poubelle du 1er interrupteur
        self.even = False                    # après un échec, il est dans une poubelle paire
        self._last: int | None = None        # dernière poubelle fouillée
        self._reading = False                # dialogue en cours, déjà compté
        self._lock = False

    def options(self) -> list[int]:
        """Poubelles encore possibles, dans l'ordre où le professeur les essaie."""
        if self.first is None:
            cans = range(0, len(self.index), 2 if self.even else 1)
        else:
            cans = [*self.data["second_lock_candidates"][self.first], self.data["second_lock_bug_can"]]
        return [c for c in cans if c not in self.tried and c != self.first]

    def update(self, state: GameState) -> None:
        if state.map_id != self.map_id:
            self.tried.clear()
            self._reading = False
            return
        if state.battle is not None:
            return
        if detect_mode(state) is not Mode.DIALOG:
            self._reading = False
        elif not self._reading:
            self._reading = True
            dx, dy = AHEAD.get(state.facing, (0, 0))
            can = self.index.get((state.x + dx, state.y + dy))
            if can is not None and not state.scripted:
                self._last = can
                self.tried.add(can)
        lock = state.flag(FIRST_LOCK)
        if lock != self._lock:               # trouvé, ou mauvaise poubelle : tout est à refaire
            self._lock = lock
            self.tried.clear()
            self.first = self._last if lock else None
            self.even = self.data["first_lock_after_reset"] == "even"
        if not self.options():
            self.tried.clear()               # recommencer la fouille


class TrashCanSkill(Navigating, BaseSkill):
    name = "trash_cans"
    budget_steps = 3000
    handles_menus = True

    def __init__(self, memory: TrashCanMemory | None = None) -> None:
        super().__init__()
        self.memory = memory or TrashCanMemory()

    def start(self, goal: Goal, state: GameState) -> None:
        super().start(goal, state)
        self.map = self.memory.data["map"]
        self.nav = NavigationSkill()
        self.target: int | None = None       # poubelle à fouiller

    def _act(self, state: GameState) -> Button | None:
        self.memory.update(state)
        if detect_mode(state) is not Mode.OVERWORLD:
            return dialog_button(state, choose=self.menu_choice)
        if state.flag(SECOND_LOCK):
            self.done = True
            return None
        can = self.memory.options()[0]
        # Fouille terminée sans dialogue (le A n'a pas été joué) : on y retourne.
        if can != self.target or self.nav.status(state) is SkillStatus.SUCCESS:
            self.target = can
            x, y = self.memory.data["cans"][can]
            nav = Navigator.from_state(state)
            targets = facing_squares(nav, self.map, x, y)
            self.nav.start(Goal("navigate", {"map": self.map, "interact": True, "targets": [
                [sq.x, sq.y, face] for sq, face in targets.items()]}), state)
        button = self.nav.act(state)
        if self.nav.status(state) in (SkillStatus.FAILURE, SkillStatus.TIMEOUT):
            self.fail(f"poubelle {self.target} : {self.nav.failure or 'timeout'}")
        return button

    def _succeeded(self, state: GameState) -> bool:
        return state.flag(SECOND_LOCK) and detect_mode(state) is Mode.OVERWORLD

