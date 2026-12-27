"""MenuSkills (macros scriptées) : apprendre une CS/CT, utiliser une capacité de terrain,
acheter en boutique.

Les menus sont reconnus à l'écran (pokeblue.skills.menu_reader) : menu Start, sac,
USE/TOSS, liste de l'équipe, sous-menu d'un Pokémon, question OUI/NON, choix de
l'attaque à oublier. Chaque macro est une petite machine à états pilotée par ce
qu'affiche l'écran, jamais par une séquence de boutons aveugle.
"""

from __future__ import annotations

from pokeblue.knowledge.gen1_data import ITEM_IDS, ITEMS, MOVE_IDS, MOVES
from pokeblue.knowledge.maps import load_map
from pokeblue.skills.base import BaseSkill, Button, Goal, SkillStatus
from pokeblue.skills.dialog import dialog_button
from pokeblue.skills.menu_reader import Menu, read_menu, screen_text
from pokeblue.skills.navigation import Navigating, NavigationSkill
from pokeblue.state.game_state import GameState, PartyMon
from pokeblue.state.mode_detector import Mode, detect_mode
from pokeblue.state.screen import Screen

FIRST_HM, FIRST_TM = ITEM_IDS["HM_CUT"], ITEM_IDS["TM_MEGA_PUNCH"]   # HM01, TM01


# Attaques des CS (HM_CUT…HM_FLASH) : une fois apprises, le jeu refuse de les effacer.
HM_MOVES = {ITEMS[i].removeprefix("HM_") for i in range(FIRST_HM, FIRST_TM) if i in ITEMS}


def item_label(item_id: int) -> str:
    """Nom affiché dans le sac (HM01, TM34, DOME FOSSIL…)."""
    if FIRST_HM <= item_id < FIRST_TM:
        return f"HM{item_id - FIRST_HM + 1:02d}"
    if item_id >= FIRST_TM:
        return f"TM{item_id - FIRST_TM + 1:02d}"
    return ITEMS[item_id].replace("_", " ")


def _letters(label: str) -> str:
    """Lettres et chiffres seuls : le jeu écrit « S.S.TICKET » et « POKé BALL »."""
    return "".join(c for c in label.upper().replace("É", "E") if c.isalnum())


def bag_button(menu: Menu, state: GameState, item_id: int) -> Button:
    """Rapproche le curseur du sac de l'objet voulu (la liste défile par 4)."""
    labels = [_letters(item_label(item)) for item, _ in state.bag] + ["CANCEL"]
    target = next(i for i, (item, _) in enumerate(state.bag) if item == item_id)
    if not menu.options:
        return "down"
    # N'importe quelle ligne reconnue situe la liste, pas seulement la première.
    first = next((labels.index(_letters(option.text)) - row for row, option in enumerate(menu.options)
                  if _letters(option.text) in labels), None)
    if first is None:
        return "down"
    current = first + max(menu.selected, 0)
    if current == target:
        return "a"
    return "down" if target > current else "up"


def knows(mon: PartyMon, move: str) -> bool:
    return MOVE_IDS[move] in mon.moves


def weakest_move_slot(mon: PartyMon) -> int:
    """Attaque à oublier : la moins utile en dégâts (les attaques de statut d'abord)."""
    def value(slot: int) -> float:
        move = MOVES[mon.moves[slot]] if mon.moves[slot] else None
        if move is None:
            return -1.0
        stab = 1.5 if move.type in mon.types else 1.0
        return move.power * stab * move.accuracy / 100
    # Une CS ne s'oublie pas (« HM techniques can't be deleted! »).
    slots = [i for i, move in enumerate(mon.moves) if not move or MOVES[move].name not in HM_MOVES]
    return min(slots, key=value)


def _start_menu(menu: Menu) -> bool:
    return menu.index_of("ITEM") >= 0 and menu.index_of("EXIT") >= 0


def _party_list(menu: Menu, state: GameState) -> bool:
    return menu.cursor_x == 0 and bool(state.party)


def _party_button(menu: Menu, index: int) -> Button:
    current = menu.cursor_y // 2         # un Pokémon toutes les deux lignes
    if current == index:
        return "a"
    return "down" if index > current else "up"


class TeachMoveSkill(BaseSkill):
    """Apprendre la CS/CT `item` (attaque `move`) au Pokémon `party_index` (défaut 0)."""

    name = "teach"
    budget_steps = 300
    handles_menus = True

    def _act(self, state: GameState) -> Button | None:
        index = self.goal.get("party_index", 0)
        mon = state.party[index]
        mode = detect_mode(state)
        if mode is Mode.TRANSITION:
            return None
        if knows(mon, self.goal["move"]):
            self.done = mode is Mode.OVERWORLD
            return None if self.done else "b"
        if mode is Mode.OVERWORLD:
            if not state.item_count(ITEM_IDS[self.goal["item"]]):
                self.fail(f"{self.goal['item']} absent du sac")
                return None
            return "start"
        if mode is Mode.DIALOG:
            return "a"
        screen = Screen(state.tilemap)
        menu = read_menu(screen)
        if menu is None:
            return "a"
        text = screen_text(screen).upper()
        if menu.index_of("YES") >= 0 and menu.index_of("NO") >= 0:
            return dialog_button(state)                         # apprendre / effacer : OUI
        if "FORGOTTEN" in text:
            return menu.press_towards(weakest_move_slot(mon))
        if _start_menu(menu):
            return menu.press_towards(menu.index_of("ITEM"))
        if menu.index_of("USE") >= 0 and menu.index_of("TOSS") >= 0:
            return menu.press_towards(menu.index_of("USE"))
        if _party_list(menu, state):
            return _party_button(menu, index)
        return bag_button(menu, state, ITEM_IDS[self.goal["item"]])


class FieldMoveSkill(BaseSkill):
    """Utiliser une capacité de terrain (CUT, SURF, STRENGTH…) depuis le menu Équipe.

    Le joueur doit déjà faire face à l'obstacle (NavigationSkill s'en charge)."""

    name = "field_move"
    budget_steps = 120
    handles_menus = True

    def start(self, goal: Goal, state: GameState) -> None:
        super().start(goal, state)
        self.used = False

    def _act(self, state: GameState) -> Button | None:
        mode = detect_mode(state)
        move = self.goal["move"]
        if mode is Mode.TRANSITION or (mode is Mode.OVERWORLD and state.scripted):
            return None
        if mode is Mode.OVERWORLD:
            if self.used:
                self.done = True
                return None
            if not any(knows(mon, move) for mon in state.party):
                self.fail(f"aucun Pokémon ne connaît {move}")
                return None
            return "start"
        if mode is Mode.DIALOG:
            return "a"
        screen = Screen(state.tilemap)
        menu = read_menu(screen)
        if menu is None:
            return "a"
        if self.used:
            return "b"
        if _start_menu(menu):
            return menu.press_towards(menu.index_of("MON"))      # POKéMON
        sub = menu.index_of(move)
        if sub >= 0 and menu.cursor_x > 0:
            button = menu.press_towards(sub)
            self.used = button == "a"
            return button
        if _party_list(menu, state):
            index = next(i for i, mon in enumerate(state.party) if knows(mon, move))
            return _party_button(menu, index)
        return "b"


class MedicineSkill(BaseSkill):
    """Utiliser hors combat l'objet de soin `item` du sac sur le Pokémon `party_index`."""

    name = "medicine"
    budget_steps = 200
    handles_menus = True

    def start(self, goal: Goal, state: GameState) -> None:
        super().start(goal, state)
        self.item = ITEM_IDS[goal["item"]]
        self.before = state.item_count(self.item)

    def _act(self, state: GameState) -> Button | None:
        mode = detect_mode(state)
        if mode is Mode.TRANSITION or (mode is Mode.OVERWORLD and state.scripted):
            return None
        used = state.item_count(self.item) < self.before
        if mode is Mode.OVERWORLD:
            if used:
                self.done = True
                return None
            if not self.before:
                self.fail(f"{self.goal['item']} absent du sac")
                return None
            return "start"
        if mode is Mode.DIALOG:
            return "a"
        menu = read_menu(Screen(state.tilemap))
        if menu is None:
            return "a"
        if used:
            return "b"
        if _start_menu(menu):
            return menu.press_towards(menu.index_of("ITEM"))
        if menu.index_of("USE") >= 0 and menu.index_of("TOSS") >= 0:
            return menu.press_towards(menu.index_of("USE"))
        if _party_list(menu, state):
            return _party_button(menu, self.goal.get("party_index", 0))
        return bag_button(menu, state, self.item)


def _price_below(screen: Screen, row: int) -> int | None:
    """Prix affiché sous une ligne de la liste d'une boutique (« ¥300 »)."""
    if row + 1 >= len(screen.text_rows()):
        return None
    text = screen.text_rows(" ")[row + 1]
    digits = "".join(c for c in text.split("¥")[-1] if c.isdigit()) if "¥" in text else ""
    return int(digits) if digits else None


class BuySkill(Navigating, BaseSkill):
    """Vendre les objets `sell` du sac, puis acheter `quantity` exemplaires de `item`, auprès
    du vendeur `clerk` de `map`.

    Achat à l'unité (quantité 1 validée par A) : plus lent qu'une saisie de quantité,
    mais sans état caché. S'arrête quand l'argent ne suffit plus."""

    name = "buy"
    budget_steps = 1500
    handles_menus = True

    def start(self, goal: Goal, state: GameState) -> None:
        super().start(goal, state)
        self.nav = NavigationSkill()
        self.nav_started = False
        self.item = ITEM_IDS[goal["item"]]
        self.target = state.item_count(self.item) + goal.get("quantity", 1)
        self.finished = False                  # assez acheté (ou plus d'argent) : sortir
        self.talked = False
        self.selling = False                   # liste du sac ouverte par SELL

    def _to_sell(self, state: GameState) -> int | None:
        return next((ITEM_IDS[i] for i in self.goal.get("sell", ()) if state.item_count(ITEM_IDS[i])), None)

    def _act(self, state: GameState) -> Button | None:
        mode = detect_mode(state)
        if mode is Mode.TRANSITION:
            return None
        if state.item_count(self.item) >= self.target:
            self.finished = True
        if mode is Mode.OVERWORLD:
            if self.talked and not state.scripted:
                self.done = True
                return None
            if not self.nav_started:
                self.nav.start(Goal("navigate", {"map": self.goal["map"], "object": self.goal["clerk"],
                                                 "interact": True}), state)
                self.nav_started = True
            button = self.nav.act(state)
            self.talked = self.nav.interacted
            if self.nav.status(state) in (SkillStatus.FAILURE, SkillStatus.TIMEOUT):
                self.fail(f"navigation : {self.nav.failure or 'timeout'}")
            return button
        if mode is Mode.DIALOG:
            return "a"
        screen = Screen(state.tilemap)
        menu = read_menu(screen)
        if menu is None:
            return "a"
        if self.menu_choice and menu.index_of(self.menu_choice) >= 0:     # étage d'ascenseur
            return menu.press_towards(menu.index_of(self.menu_choice))
        if menu.index_of("BUY") >= 0 and menu.index_of("QUIT") >= 0:
            self.selling = self._to_sell(state) is not None
            if self.selling:
                return menu.press_towards(menu.index_of("SELL"))
            return menu.press_towards(menu.index_of("QUIT" if self.finished else "BUY"))
        if menu.index_of("YES") >= 0 and menu.index_of("NO") >= 0:
            return menu.press_towards(menu.index_of("YES"))
        if self.selling:
            junk = self._to_sell(state)
            return "b" if junk is None else bag_button(menu, state, junk)
        index = menu.index_of(item_label(self.item))
        if self.finished:
            return "b"
        if index < 0:
            return self._scroll(menu)
        price = _price_below(screen, menu.options[index].row)
        if price is not None and state.money < price:
            self.finished = True
            return "b"
        return menu.press_towards(index)

    def _scroll(self, menu: Menu) -> Button:
        """Article hors de l'écran (4 lignes visibles) : faire défiler la liste du vendeur."""
        clerk = next(o for o in load_map(self.goal["map"]).objects if o.name == self.goal["clerk"])
        shown = [i for i, name in enumerate(clerk.mart or ()) if menu.index_of(item_label(ITEM_IDS[name])) >= 0]
        if not shown or self.goal["item"] not in clerk.mart:
            return "b"
        return "down" if clerk.mart.index(self.goal["item"]) > shown[0] else "up"


class UseItemSkill(Navigating, BaseSkill):
    """Aller sur l'une des `squares` de `map` puis utiliser `item` depuis le sac
    (Pokéflûte devant Ronflex…)."""

    name = "use_item"
    budget_steps = 1500
    handles_menus = True

    def start(self, goal: Goal, state: GameState) -> None:
        super().start(goal, state)
        self.nav = NavigationSkill()
        self.nav.start(Goal("navigate", {"map": goal["map"], "squares": goal["squares"]}), state)
        self.item = ITEM_IDS[goal["item"]]
        self.used = False

    def _act(self, state: GameState) -> Button | None:
        mode = detect_mode(state)
        if mode is Mode.TRANSITION or (mode is Mode.OVERWORLD and state.scripted):
            return None
        if mode is Mode.OVERWORLD:
            if self.used:
                self.done = True
                return None
            if self.nav.status(state) is not SkillStatus.SUCCESS:
                button = self.nav.act(state)
                if self.nav.status(state) in (SkillStatus.FAILURE, SkillStatus.TIMEOUT):
                    self.fail(f"navigation : {self.nav.failure or 'timeout'}")
                if button is not None or self.nav.status(state) is not SkillStatus.SUCCESS:
                    return button
            if not state.item_count(self.item):
                self.fail(f"{self.goal['item']} absent du sac")
                return None
            return "start"
        if mode is Mode.DIALOG:
            return "a"
        screen = Screen(state.tilemap)
        menu = read_menu(screen)
        if menu is None:
            return "a"
        if self.used:
            return dialog_button(state)
        if _start_menu(menu):
            return menu.press_towards(menu.index_of("ITEM"))
        if menu.index_of("USE") >= 0 and menu.index_of("TOSS") >= 0:
            index = menu.index_of("USE")
            self.used = menu.selected == index
            return menu.press_towards(index)
        return bag_button(menu, state, self.item)
