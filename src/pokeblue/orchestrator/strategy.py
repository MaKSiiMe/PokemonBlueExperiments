"""StrategySkill (baseline à règles) : quel objectif poursuivre maintenant ?

Règles, dans l'ordre :
1. équipe vide → jalon courant (le starter) ;
2. PV du Pokémon de tête sous `heal_below`, Pokémon K.O. ou bonnes attaques presque sans PP
   → soin ; devant un combat de jalon avec un Centre tout près, on part soigné ;
3. CS dans le sac, badge obtenu, attaque inconnue de l'équipe → l'apprendre ;
   moins de `min_potions` potions et assez d'argent → boutique la plus proche ; dès que
   l'argent le permet, une réserve de soins forts (Hyper Potion, Guérison), plus grande
   avant la Ligue ; sac presque plein → vendre ce qui ne sert pas (CT, Balls…) ;
4. niveau maximal de l'équipe sous le niveau conseillé du jalon → entraînement dans
   l'herbe atteignable la plus proche ;
   (dans les salles de la Ligue, dont on ne ressort pas, 2 à 4 sont remplacées par un soin
   pris dans le sac avant chaque combat) ;
5. sinon → objectif du jalon courant (`approach` / `steps` de progression.yaml, ou
   règle générique : aller sur la carte cible et parler au dresseur ciblé).

La décision est une fonction de l'état : l'orchestrateur la réévalue à chaque point
de décision (fin de skill, retour dans l'overworld après une scène ou un combat).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from pokeblue.knowledge.gen1_data import (
    EVENT_IDS,
    ITEM_IDS,
    ITEM_PRICES,
    ITEMS,
    MAPS,
    MOVE_IDS,
    MOVES,
    SPECIES,
    is_damaging,
)
from pokeblue.knowledge.maps import load_map, map_names
from pokeblue.knowledge.navigation import FIELD_MOVES, Navigator, Progress, Square
from pokeblue.knowledge.progression import (
    Milestone,
    next_milestone,
    required_level,
    rival_starter_name,
)
from pokeblue.skills.base import Goal
from pokeblue.skills.battle import HEALING_ITEMS, healing_item
from pokeblue.skills.field import cave_squares, grass_squares, nurse_squares
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import GameState


@dataclass(frozen=True)
class StrategyConfig:
    heal_below: float = 0.5          # fraction des PV de l'équipe
    train_margin: int = 0            # niveaux au-delà du niveau conseillé
    boss_heal_below: float = 0.9     # près d'un Centre, avant un combat de jalon
    boss_center_distance: int = 60   # cases jusqu'au Centre pour y passer avant ce combat
    league_heal_below: float = 0.7   # entre deux combats de la Ligue : soin du sac
    battle_heal_below: float = 0.25  # Potion en combat sous cette fraction des PV
    flee_below: float = 0.25         # fuite d'un combat sauvage sous cette fraction des PV
    flee_when_ready: bool = True     # fuir les combats sauvages une fois le niveau atteint
    min_potions: int = 3             # en dessous : passer en boutique…
    buy_potions: int = 5             # … en acheter autant…
    shop_money: int = 1500           # … si l'on a au moins cet argent
    strong_min: int = 4              # soins forts : en dessous, refaire la réserve…
    strong_stock: int = 10           # … jusqu'à ce nombre
    league_stock: int = 20           # Guérisons achetées au Plateau Indigo avant la Ligue
    league_revives: int = 3          # et Rappels, achetés en premier
    money_reserve: int = 1000        # argent gardé (entrée du Parc Safari)
    bag_limit: int = 17              # cases du sac (sur 20) au-delà desquelles on vend
    starter: str = "BULBASAUR"       # BULBASAUR, CHARMANDER ou SQUIRTLE (Pokéball du labo)


def max_level(state: GameState) -> int:
    return max((mon.level for mon in state.party), default=0)


def needs_heal(state: GameState, threshold: float) -> bool:
    if not state.party:
        return False
    if any(mon.hp == 0 for mon in state.party):
        return True
    return any(mon.hp < threshold * mon.max_hp or strong_pp(mon) < MIN_STRONG_PP
               for mon in fighters(state))


def fighters(state: GameState) -> list:
    """Pokémon qui combattent vraiment (Lokhlass ne sert qu'à Surf et Force)."""
    top = max_level(state)
    return [mon for mon in state.party if mon.level >= top - FIGHTER_GAP]


def strong_pp(mon) -> int:
    """PP restants des attaques qui comptent : au moins la moitié des dégâts de la meilleure."""
    def value(move: int) -> float:
        return MOVES[move].power * (1.5 if MOVES[move].type in mon.types else 1.0)
    damaging = [(value(m), pp) for m, pp in zip(mon.moves, mon.pp, strict=True) if m and is_damaging(m)]
    best = max((v for v, _ in damaging), default=0)
    return sum(pp for v, pp in damaging if v >= best / 2)


FIGHTER_GAP = 20                     # niveaux d'écart avec le meilleur
TMS = {"TM_THUNDERBOLT": "ZAPDOS"}    # CT gardées, et pour qui
MIN_STRONG_PP = 3                    # en dessous, retour au Centre
STRONG_ITEMS = ("FULL_RESTORE", "MAX_POTION", "HYPER_POTION")
REVIVES = ("REVIVE", "MAX_REVIVE")
KEPT_ITEMS = {*HEALING_ITEMS, *REVIVES, "FRESH_WATER", "SODA_POP", "LEMONADE", "RARE_CANDY"}


LEAGUE_ROOMS = ("LORELEIS_ROOM", "BRUNOS_ROOM", "AGATHAS_ROOM", "LANCES_ROOM", "CHAMPIONS_ROOM")


def sellable(state: GameState) -> list[str]:
    """Objets du sac que la baseline n'utilise jamais et qui se vendent (ITEM_PRICES)."""
    names = [ITEMS[item] for item, qty in state.bag if qty and item in ITEMS]
    wanted = {tm for tm, name in TMS.items()
              if not any(SPECIES[mon.species].name == name and MOVE_IDS[tm.removeprefix("TM_")] in mon.moves
                         for mon in state.party)}
    return [n for n in names if ITEM_PRICES.get(n) and n not in KEPT_ITEMS | wanted]


def tm_to_teach(state: GameState) -> Goal | None:
    for tm, name in TMS.items():
        move = tm.removeprefix("TM_")
        index = next((i for i, mon in enumerate(state.party) if SPECIES[mon.species].name == name
                      and MOVE_IDS[move] not in mon.moves), None)
        if index is not None and state.item_count(ITEM_IDS[tm]):
            return Goal("teach", {"item": tm, "move": move, "party_index": index})
    return None


def _here(state: GameState) -> str:
    return MAPS[state.map_id].name


def hm_to_teach(state: GameState) -> Goal | None:
    """CS du sac utilisable hors combat (badge obtenu) qu'aucun Pokémon ne connaît :
    elle est apprise au premier Pokémon de l'équipe qui en est capable (tmhm)."""
    for move, badge in FIELD_MOVES.values():
        item = ITEM_IDS[f"HM_{move}"]
        known = any(MOVE_IDS[move] in mon.moves for mon in state.party)
        if not state.item_count(item) or known or not state.has_badge(getattr(sym, f"BIT_{badge}")):
            continue
        able = next((i for i, mon in enumerate(state.party)
                     if MOVE_IDS[move] in SPECIES[mon.species].tmhm), None)
        if able is not None:
            return Goal("teach", {"item": f"HM_{move}", "move": move, "party_index": able})
    return None


# ── Objectif d'un jalon ───────────────────────────────────────────────────────

def trainer_object(m: Milestone) -> str | None:
    """Objet du dresseur ciblé par le jalon sur sa carte (classe et n° d'équipe)."""
    if m.trainer_class is None:
        return None
    for obj in load_map(m.target_map).objects:
        if obj.trainer and obj.trainer[0] == m.trainer_class and (
                m.trainer_party is None or obj.trainer[1] == m.trainer_party):
            return obj.name
    return None


STARTER_BALL = "OAKSLAB_{}_POKE_BALL"
STARTERS = ("BULBASAUR", "CHARMANDER", "SQUIRTLE")


def milestone_goal(state: GameState, m: Milestone, starter: str = "BULBASAUR") -> Goal:
    """`approach` du jalon (progression.yaml), sinon : parler au dresseur ciblé, ou à
    défaut entrer dans la carte cible. `starter` remplace la Pokéball de Bulbizarre,
    choix écrit dans progression.yaml."""
    approach = m.current_approach(Progress.from_state(state))
    if approach and approach.get("object") == STARTER_BALL.format("BULBASAUR"):
        approach = {**approach, "object": STARTER_BALL.format(starter)}
    if approach and "skill" in approach:
        return Goal(approach["skill"], {k: v for k, v in approach.items() if k != "skill"})
    if approach:
        return Goal("navigate", {"map": m.target_map, **approach})
    obj = trainer_object(m)
    if obj:
        return Goal("navigate", {"map": m.target_map, "object": obj, "interact": True})
    return Goal("navigate", {"map": m.target_map})


# ── Stratégie ─────────────────────────────────────────────────────────────────

class Strategy:
    def __init__(self, config: StrategyConfig | None = None) -> None:
        self.config = config or StrategyConfig()

    def milestone(self, state: GameState) -> Milestone | None:
        return next_milestone(state)

    def target_level(self, state: GameState, m: Milestone) -> int:
        return required_level(m, rival_starter_name(state)) + self.config.train_margin

    def decide(self, state: GameState) -> Goal:
        m = self.milestone(state)
        if m is None:
            return Goal("done")
        if not state.party:
            return self.milestone_goal(state, m)
        if _here(state) in LEAGUE_ROOMS:
            return self._league_medicine(state) or self.milestone_goal(state, m)
        if needs_heal(state, self.config.heal_below) and self._center_reachable(state):
            return Goal("heal")
        if m.trainer_class and needs_heal(state, self.config.boss_heal_below) and self._center_near(state):
            return Goal("heal")
        teach = hm_to_teach(state) or tm_to_teach(state)
        if teach:
            return teach
        shopping = self.shopping_goal(state, m)
        if shopping:
            return shopping
        level = self.target_level(state, m)
        if max_level(state) < level:
            grass_map = self.training_map(state)
            if grass_map:
                return Goal("train", {"map": grass_map, "until_level": level,
                                      "min_hp": self.config.heal_below, "milestone": m.id})
        return self.milestone_goal(state, m)

    def _league_medicine(self, state: GameState) -> Goal | None:
        for index, mon in enumerate(state.party):
            if mon.hp == 0 and mon in fighters(state):
                revive = next((i for i in REVIVES if state.item_count(ITEM_IDS[i])), None)
                if revive:
                    return Goal("medicine", {"item": revive, "party_index": index})
            item = healing_item(state, mon)
            if item is not None and 0 < mon.hp < self.config.league_heal_below * mon.max_hp \
                    and mon in fighters(state):
                return Goal("medicine", {"item": ITEMS[item], "party_index": index})
        return None

    def milestone_goal(self, state: GameState, m: Milestone) -> Goal:
        goal = milestone_goal(state, m, self.config.starter)
        return Goal(goal.kind, {**goal.params, "milestone": m.id})

    def battle_goal(self, state: GameState) -> Goal:
        m = self.milestone(state)
        ready = m is None or max_level(state) >= self.target_level(state, m)
        # Sur la carte cible du jalon, un combat « sauvage » est souvent le jalon lui-même
        # (Ossatueur spectral, Ronflex) : le fuir relancerait le script.
        scripted = m is not None and _here(state) in (m.target_map, (m.approach or {}).get("map"))
        catch = (m.approach or {}).get("catch") if m is not None else None
        return Goal("battle", {"catch": catch, "flee_wild": self.config.flee_when_ready and ready and not scripted,
                               "heal_below": self.config.battle_heal_below,
                               "flee_below": self.config.flee_below})

    def shopping_goal(self, state: GameState, m: Milestone) -> Goal | None:
        """Soins à racheter, objets inutiles à vendre ; None : rien à faire en boutique."""
        cfg = self.config
        if not state.flag(EVENT_IDS["EVENT_OAK_GOT_PARCEL"]):
            return None          # le vendeur de Jadielle ne fait que remettre le colis
        junk = sellable(state)
        money = state.money + sum(ITEM_PRICES[i] // 2 for i in junk) - cfg.money_reserve
        league = m.target_map == "LORELEIS_ROOM"
        wanted = STRONG_ITEMS[:1] if league else STRONG_ITEMS
        strong = sum(state.item_count(ITEM_IDS[i]) for i in wanted)
        stock = cfg.league_stock if league else cfg.strong_stock
        revives = sum(state.item_count(ITEM_IDS[i]) for i in REVIVES)
        if league and revives < cfg.league_revives:
            goal = self._buy_goal(state, REVIVES, junk, lambda i: min(cfg.league_revives - revives,
                                                                      money // ITEM_PRICES[i]))
            if goal and goal["quantity"]:
                return goal
        if strong < (stock if league else cfg.strong_min):
            goal = self._buy_goal(state, wanted, junk, lambda i: min(stock - strong, money // ITEM_PRICES[i]))
            if goal and goal["quantity"] >= (1 if league else 2):
                return goal
        potions = sum(state.item_count(ITEM_IDS[i]) for i in HEALING_ITEMS)
        if potions < cfg.min_potions and state.money >= cfg.shop_money:
            return self._buy_goal(state, HEALING_ITEMS, junk, lambda i: cfg.buy_potions)
        if len(state.bag) >= cfg.bag_limit and junk:
            return self._buy_goal(state, HEALING_ITEMS, junk, lambda i: 0)
        return None

    def _buy_goal(self, state: GameState, items, junk: list[str], quantity) -> Goal | None:
        """Aller chez le vendeur le plus proche qui propose l'un des `items` (le premier
        qu'il vend dans l'ordre donné)."""
        clerks = {}
        for name in map_names():
            for obj in load_map(name).objects:
                sold = [i for i in items if obj.mart and i in obj.mart]
                if sold and name not in clerks:
                    clerks[name] = (obj.name, sold[0])
        found = self._nearest(state, lambda sq: sq.map in clerks)
        if found is None or found.map not in clerks:
            return None
        clerk, item = clerks[found.map]
        return Goal("buy", {"map": found.map, "clerk": clerk, "item": item,
                            "quantity": max(quantity(item), 0), "sell": tuple(junk)})

    # ── Requêtes de carte ─────────────────────────────────────────────────────

    def _center_reachable(self, state: GameState) -> bool:
        nurses = nurse_squares(state, Navigator.from_state(state))
        return self._nearest(state, lambda sq: sq in nurses) is not None

    def _center_near(self, state: GameState) -> bool:
        nav = Navigator.from_state(state)
        nurses = nurse_squares(state, nav)
        path, lever = nav.reach(Square(_here(state), state.x, state.y), lambda sq: sq in nurses)
        return path is not None and lever is None and len(path) <= self.config.boss_center_distance

    def training_map(self, state: GameState) -> str | None:
        """Carte avec de l'herbe la plus proche (en cases), Pokémon sauvages pas trop forts.
        À défaut d'herbe accessible sans rouvrir de barrière (au-delà de la Route Victoire,
        elles se referment derrière le joueur), la grotte la plus proche."""
        tame = [name for name in map_names() if (wild := load_map(name).wild) and wild.grass_rate
                and max(lv for lv, _ in wild.grass) <= max_level(state) + 2]
        nav = Navigator.from_state(state)
        start = Square(_here(state), state.x, state.y)
        for squares_of in (grass_squares, partial(cave_squares, state)):
            maps = {name: set(squares) for name in tame if (squares := squares_of(name))}
            path, lever = nav.reach(start, lambda sq, maps=maps: (sq.x, sq.y) in maps.get(sq.map, ()))
            if lever is not None:
                return start.map
            if path and not any((sq.x, sq.y) in nav.grid(sq.map).doors for sq in path.squares):
                return path.squares[-1].map
        return None

    @staticmethod
    def _nearest(state: GameState, predicate) -> Square | None:
        nav = Navigator.from_state(state)
        start = Square(_here(state), state.x, state.y)
        path, lever = nav.reach(start, predicate)
        if lever is not None:                   # il faudra passer par un interrupteur
            return start
        return path.squares[-1] if path else None
