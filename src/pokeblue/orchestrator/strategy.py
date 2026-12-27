"""StrategySkill (baseline à règles) : quel objectif poursuivre maintenant ?

Règles, dans l'ordre :
1. équipe vide → jalon courant (le starter) ;
2. PV du Pokémon de tête sous `heal_below`, Pokémon K.O. ou bonnes attaques presque sans PP
   → soin ; devant un combat de jalon avec un Centre tout près, on part soigné ;
3. CS dans le sac, badge obtenu, attaque inconnue de l'équipe → l'apprendre ;
   moins de `min_potions` potions et assez d'argent → boutique la plus proche ; dès que
   l'argent le permet, une réserve de soins forts (Hyper Potion, Guérison), plus grande
   avant la Ligue ; sac presque plein → vendre ce qui ne sert pas (CT, Balls…) ;
4. niveau maximal de l'équipe sous le niveau conseillé du jalon (plus haut face à un
   adversaire avantagé par son type, ou après une défaite) → entraînement là où ce niveau
   sera atteint le plus vite, trajet et soins compris ;
   (dans les salles de la Ligue, dont on ne ressort pas, 2 à 4 sont remplacées par un soin
   pris dans le sac avant chaque combat) ;
5. sinon → objectif du jalon courant (`approach` / `steps` de progression.yaml, ou
   règle générique : aller sur la carte cible et parler au dresseur ciblé).

Hormis le compte des défaites (`defeats`), la décision ne dépend que de l'état :
l'orchestrateur la réévalue à chaque point de décision (fin de skill, retour dans
l'overworld après une scène ou un combat).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from pokeblue.knowledge.experience import (
    exp_for_level,
    trainer_exp,
    wild_danger,
    wild_exp,
    wild_share,
)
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
    is_special_type,
    type_multiplier,
)
from pokeblue.knowledge.maps import load_map, map_names
from pokeblue.knowledge.navigation import (
    FIELD_MOVES,
    FLY,
    OUTSIDE_TILESETS,
    Ability,
    Navigator,
    Progress,
    RoadTrainer,
    Square,
    can_fly,
    fly_towns,
    road_trainers,
)
from pokeblue.knowledge.progression import (
    Milestone,
    missing_requirements,
    open_milestones,
    required_level,
    rival_starter_name,
)
from pokeblue.knowledge.trainers import trainer_team
from pokeblue.skills.base import Goal
from pokeblue.skills.battle import HEALING_ITEMS, healing_item
from pokeblue.skills.field import cave_squares, grass_squares, nurse_squares
from pokeblue.skills.menus import quick_options
from pokeblue.skills.moves import move_power
from pokeblue.skills.navigation import FLY_COST, REPELS, facing_squares
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import GameState


@dataclass(frozen=True)
class StrategyConfig:
    heal_below: float = 0.5          # fraction des PV de l'équipe
    train_margin: int = 0            # niveaux au-delà du niveau conseillé
    outmatched_margin: int = 5       # niveaux de plus contre un adversaire avantagé par son type
    defeat_margin: int = 2           # niveaux de plus après chaque défaite devant un jalon…
    seek_trainers: bool = True       # s'entraîner contre un dresseur s'il rapporte plus que l'herbe
    max_defeat_margin: int = 10      # … au plus (hors Ligue, où l'on retente)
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
    helper_balls: int = 8            # Poké Balls achetées pour capturer un porteur de CS
    repel_stock: int = 6             # Repousses achetées quand un vendeur est tout près…
    repel_distance: int = 40         # … à moins de ce nombre de cases…
    repel_money: int = 4000          # … et si l'on a au moins cet argent
    starter: str = "BULBASAUR"       # BULBASAUR, CHARMANDER ou SQUIRTLE (Pokéball du labo)


def max_level(state: GameState) -> int:
    return max((mon.level for mon in state.party), default=0)


def needs_heal(state: GameState, threshold: float) -> bool:
    if not state.party:
        return False
    return any(mon.hp == 0 or mon.hp < threshold * mon.max_hp or strong_pp(mon) < MIN_STRONG_PP
               for mon in fighters(state))


def fighters(state: GameState) -> list:
    """Pokémon qui combattent vraiment : le premier et ceux de son niveau, sauf les petites
    espèces capturées pour une CS (Lokhlass, trop jeune, ne sert qu'à Surf et Force)."""
    top = max_level(state)
    return [mon for i, mon in enumerate(state.party)
            if i == 0 or (mon.level >= top - FIGHTER_GAP and _base_total(mon.species) >= FIGHTER_BASE)]


def _base_total(species: int) -> int:
    s = SPECIES.get(species)
    return 0 if s is None else s.hp + s.attack + s.defense + s.speed + s.special


def can_learn(species: int, move: str) -> bool:
    return species in SPECIES and MOVE_IDS[move] in SPECIES[species].tmhm   # 0 : capture en cours


def helper_move(state: GameState) -> str | None:
    """CS utilisable (dans le sac, badge obtenu) qu'aucun Pokémon de l'équipe ne peut
    apprendre : il faut capturer un porteur (Vol toujours, Coupe avec Carapuce)."""
    if len(state.party) >= sym.PARTY_LENGTH:
        return None
    return next((move for move, badge in HELPER_MOVES
                 if state.item_count(ITEM_IDS[f"HM_{move}"]) and state.has_badge(getattr(sym, f"BIT_{badge}"))
                 and not any(can_learn(mon.species, move) for mon in state.party)), None)


def helper_species(move: str) -> tuple[str, ...]:
    return tuple(s.name for i, s in SPECIES.items() if can_learn(i, move) and s.catch_rate >= EASY_CATCH)


def outmatched(state: GameState, m: Milestone) -> bool:
    """Le plus fort Pokémon du dresseur du jalon a l'avantage du type sur tous nos combattants,
    qui n'ont eux aucune attaque très efficace contre lui (Salamèche devant Ondine)."""
    team = m.trainer_team(rival_starter_name(state))
    if not team or not state.badges or max(mon.level for mon in team) >= OUTMATCHED_UNTIL:
        return False                   # avant le 1er badge : perdre au labo est sans effet
    ace = SPECIES[max(team, key=lambda mon: mon.level).species]
    return all(
        max(type_multiplier(t, mon.types) for t in ace.types) >= 2
        and not any(is_damaging(move) and type_multiplier(MOVES[move].type, ace.types) >= 2
                    for move in mon.moves if move)
        for mon in fighters(state))


def strong_pp(mon) -> int:
    """PP restants des attaques qui comptent : au moins la moitié des dégâts de la meilleure."""
    damaging = [(move_power(m, mon), pp) for m, pp in zip(mon.moves, mon.pp, strict=True) if m and is_damaging(m)]
    best = max((v for v, _ in damaging), default=0)
    return sum(pp for v, pp in damaging if v >= best / 2)


def short_of_pp(state: GameState, m: Milestone) -> bool:
    """L'attaque qui compte contre ce dresseur est presque épuisée. Salamèche arrivait devant
    Pierre sans Flammèche : Griffe, elle, avait encore ses PP mais ôte 2 PV à un Onix."""
    team = m.trainer_team(rival_starter_name(state))
    if not team:
        return False
    foe = SPECIES[max(team, key=lambda mon: mon.level).species]
    for mon in fighters(state):
        damage = {}
        for i, move in enumerate(mon.moves):
            if move and is_damaging(move):
                stats = (mon.special, foe.special) if is_special_type(MOVES[move].type) else (mon.attack, foe.defense)
                damage[i] = move_power(move, mon) * type_multiplier(MOVES[move].type, foe.types) * stats[0] / stats[1]
        useful = [i for i, v in damage.items() if v and v >= max(damage.values()) / 2]
        full = sum(MOVES[mon.moves[i]].pp for i in useful)
        if sum(mon.pp[i] for i in useful) < min(BOSS_PP, full / 2):
            return True
    return False


FIGHTER_GAP = 20                     # niveaux d'écart avec le meilleur
FIGHTER_BASE = 400                   # total des statistiques de base (Roucool 251, Électhor 580)
HELPER_MOVES = (FIELD_MOVES[Ability.CUT], FLY)
HELPER_BALLS = ("POKE_BALL", "GREAT_BALL")
EASY_CATCH = 190                     # taux de capture : environ une Poké Ball sur trois à pleins PV
# CT gardées, et pour qui
CHARMANDER_LINE = ("CHARMANDER", "CHARMELEON", "CHARIZARD")
SQUIRTLE_LINE = ("SQUIRTLE", "WARTORTLE", "BLASTOISE")
TMS = {"TM_THUNDERBOLT": ("ZAPDOS",), "TM_MEGA_PUNCH": CHARMANDER_LINE + SQUIRTLE_LINE,
       "TM_BODY_SLAM": ("BULBASAUR", "IVYSAUR", "VENUSAUR", *CHARMANDER_LINE, *SQUIRTLE_LINE),
       "TM_BUBBLEBEAM": SQUIRTLE_LINE, "TM_BLIZZARD": SQUIRTLE_LINE, "TM_EARTHQUAKE": ("CHARIZARD", "BLASTOISE")}
CANDY = "RARE_CANDY"                 # gardé pour la Ligue, où un niveau coûte le plus de combats
OUTMATCHED_UNTIL = 40                # au-delà, un niveau coûte plus cher qu'une défaite
BOSS_PP = 10                         # PP utiles voulus avant un combat de jalon
MIN_STRONG_PP = 3                    # en dessous, retour au Centre
# Coût d'un entraînement, en actions (mesuré avec les options rapides)
FIGHT_ACTIONS = 35                   # un combat sauvage
TRAINER_ACTIONS, ENEMY_ACTIONS = 60, 45     # un dresseur : dialogues, puis chaque Pokémon
SEEK_TRIES = 10                      # décisions sur la même case avant d'abandonner un dresseur
FIGHTS_PER_HEAL = 8                  # combats entre deux passages au Centre, à types neutres
CATCH_TRIES = 3                      # rencontres de l'espèce avant une capture réussie
FAR = 300                            # Centre inaccessible à pied (Vol, défaite)
STRONG_ITEMS = ("FULL_RESTORE", "MAX_POTION", "HYPER_POTION")
REVIVES = ("REVIVE", "MAX_REVIVE")
KEPT_ITEMS = {*HEALING_ITEMS, *REVIVES, *REPELS, "FRESH_WATER", "SODA_POP", "LEMONADE", "RARE_CANDY",
              "POKE_DOLL"}


LEAGUE_ROOMS = ("LORELEIS_ROOM", "BRUNOS_ROOM", "AGATHAS_ROOM", "LANCES_ROOM", "CHAMPIONS_ROOM")


def sellable(state: GameState) -> list[str]:
    """Objets du sac que la baseline n'utilise jamais et qui se vendent (ITEM_PRICES)."""
    names = [ITEMS[item] for item, qty in state.bag if qty and item in ITEMS]
    wanted = set(HELPER_BALLS) if helper_move(state) else set()
    wanted |= {tm for tm in TMS if not _taught(state, tm)}
    return [n for n in names if ITEM_PRICES.get(n) and n not in KEPT_ITEMS | wanted]


def _taught(state: GameState, tm: str) -> bool:
    return any(SPECIES[mon.species].name in TMS[tm] and MOVE_IDS[tm.removeprefix("TM_")] in mon.moves
               for mon in state.party)


def tm_to_teach(state: GameState) -> Goal | None:
    for tm, names in TMS.items():
        move = tm.removeprefix("TM_")
        index = next((i for i, mon in enumerate(state.party) if SPECIES[mon.species].name in names), None)
        if index is not None and state.item_count(ITEM_IDS[tm]) and not _taught(state, tm):
            return Goal("teach", {"item": tm, "move": move, "party_index": index})
    return None


def unseen_ghosts(state: GameState) -> bool:
    """Tour Pokémon sans le Scope Sylphe : les sauvages sont des spectres que l'on ne peut
    pas attaquer (IsGhostBattle), il n'y a qu'à fuir."""
    return _here(state).startswith("POKEMON_TOWER") and not state.item_count(ITEM_IDS["SILPH_SCOPE"])


def _here(state: GameState) -> str:
    return MAPS[state.map_id].name


def hm_to_teach(state: GameState) -> Goal | None:
    """CS du sac utilisable hors combat (badge obtenu) qu'aucun Pokémon ne connaît :
    elle est apprise au premier Pokémon de l'équipe qui en est capable (tmhm)."""
    for move, badge in (*FIELD_MOVES.values(), FLY):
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
        self.defeats: Counter[str] = Counter()          # jalon → combats de dresseur perdus
        self._reach: dict[tuple, bool] = {}             # objets facultatifs encore accessibles
        self._training: tuple[tuple, str | None, float] | None = None
        self._rival: RoadTrainer | None = None          # dresseur recherché pour son expérience
        self._rival_key: tuple | None = None
        self._silent: set[int] = set()                  # dresseurs qui ne réagissent pas
        self._asked: Counter[tuple[int, Square]] = Counter()   # recherches depuis une même case

    def defeated(self, state: GameState) -> None:
        m = self.milestone(state)
        if m is not None:
            self.defeats[m.id] += 1

    def milestone(self, state: GameState) -> Milestone | None:
        """Premier jalon ouvert. Contre un adversaire qui a l'avantage du type, on fait
        d'abord ce qui reste faisable ailleurs : l'expérience y est meilleure que dans l'herbe."""
        first = next(self._open(state), None)
        if first is not None and first.cost > state.money:       # faire d'abord ce qui rapporte
            first = next((m for m in self._open(state) if m.cost <= state.money), first)
        if first is None or not state.party or not outmatched(state, first) \
                or max_level(state) >= self.target_level(state, first):
            return first
        progress = Progress.from_state(state)
        return next((m for m in self._open(state)
                     if m.cost <= state.money and not outmatched(state, m) and not missing_requirements(m, progress)), first)

    def _open(self, state: GameState) -> Iterator[Milestone]:
        """Jalons ouverts, sans les objets facultatifs que l'on ne peut plus atteindre : après
        un soin à Azuria, les corniches interdisent de revenir au Mont Sélénite."""
        return (m for m in open_milestones(state) if not m.pickup or self._within_reach(state, m))

    def _within_reach(self, state: GameState, m: Milestone) -> bool:
        key = (m.id, state.map_id, state.x, state.y, state.event_flags)
        if key not in self._reach:
            nav = Navigator.from_state(state)
            obj = next(o for o in load_map(m.target_map).objects if o.name == m.approach["object"])
            squares = facing_squares(nav, m.target_map, obj.x, obj.y)
            path, lever = nav.reach(Square(_here(state), state.x, state.y), squares.__contains__)
            self._reach[key] = path is not None or lever is not None
        return self._reach[key]

    def target_level(self, state: GameState, m: Milestone) -> int:
        margin = self.config.train_margin + (self.config.outmatched_margin if outmatched(state, m) else 0)
        if m.target_map not in LEAGUE_ROOMS:
            margin += min(self.config.defeat_margin * self.defeats[m.id], self.config.max_defeat_margin)
        return required_level(m, rival_starter_name(state)) + margin

    def decide(self, state: GameState) -> Goal:
        m = self.milestone(state)
        if m is None:
            return Goal("done")
        if state.options != quick_options(state.options) and _here(state) not in LEAGUE_ROOMS:
            return Goal("options")
        if not state.party:
            return self.milestone_goal(state, m)
        if _here(state) in LEAGUE_ROOMS:
            return self._league_medicine(state) or self.milestone_goal(state, m)
        if needs_heal(state, self.config.heal_below) and self._center_reachable(state):
            return Goal("heal")
        if m.trainer_class and (needs_heal(state, self.config.boss_heal_below) or short_of_pp(state, m)) \
                and self._center_near(state):
            return Goal("heal")
        teach = hm_to_teach(state) or tm_to_teach(state)
        if teach:
            return teach
        shopping = self.shopping_goal(state, m)
        if shopping:
            return shopping
        helper = self.helper_goal(state, m)
        if helper:
            return helper
        level = self.target_level(state, m)
        if max_level(state) < level:
            if m.target_map in LEAGUE_ROOMS and state.item_count(ITEM_IDS[CANDY]):
                lead = max(range(len(state.party)), key=lambda i: state.party[i].level)
                return Goal("medicine", {"item": CANDY, "party_index": lead})
            trainer = self.trainer_to_fight(state, level) if self.config.seek_trainers else None
            if trainer:
                return Goal("navigate", {"map": trainer.map, "milestone": m.id,
                                         "squares": sorted((sq.x, sq.y) for sq in trainer.squares)})
            grass_map = self.training_map(state, until=level)
            if grass_map:
                return Goal("train", {"map": grass_map, "until_level": level,
                                      "min_hp": self.config.heal_below, "milestone": m.id})
        return self.milestone_goal(state, m)

    def avoids_battles(self, state: GameState, goal: Goal) -> bool:
        """Repousse utile : on se déplace, au niveau voulu, sans rien chercher à capturer."""
        m = self.milestone(state)
        return goal.kind != "train" and helper_move(state) is None and m is not None \
            and (max_level(state) >= self.target_level(state, m) or unseen_ghosts(state))

    def helper_goal(self, state: GameState, m: Milestone) -> Goal | None:
        """Capturer un porteur de CS : acheter des Balls, puis arpenter l'herbe la plus proche."""
        move = helper_move(state)
        if move is None:
            return None
        if not any(state.item_count(ITEM_IDS[ball]) for ball in HELPER_BALLS):
            goal = self._buy_goal(state, HELPER_BALLS, sellable(state), lambda ball: min(
                self.config.helper_balls, state.money // ITEM_PRICES[ball]))
            return goal if goal and goal["quantity"] else None
        species = set(helper_species(move))
        area = self.training_map(state, species)
        return Goal("train", {"map": area, "until_level": 101, "min_hp": self.config.heal_below,
                              "milestone": m.id}) if area else None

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
        helper = helper_move(state)
        if catch is None and helper:
            catch = [helper_species(helper), HELPER_BALLS]
        return Goal("battle", {"catch": catch, "flee_wild": unseen_ghosts(state) or (
                                   self.config.flee_when_ready and ready and not scripted),
                               "heal_below": self.config.battle_heal_below,
                               "flee_below": self.config.flee_below})

    def shopping_goal(self, state: GameState, m: Milestone) -> Goal | None:
        """Soins à racheter, objets inutiles à vendre ; None : rien à faire en boutique."""
        cfg = self.config
        if not state.flag(EVENT_IDS["EVENT_OAK_GOT_PARCEL"]):
            return None          # le vendeur de Jadielle ne fait que remettre le colis
        junk = sellable(state)
        money = state.money + sum(ITEM_PRICES[i] // 2 for i in junk) - cfg.money_reserve
        training = max_level(state) < self.target_level(state, m)
        # Une seule visite au Plateau, au niveau voulu : à chaque combat gagné, il repartait
        # y acheter une potion.
        league = m.target_map == "LORELEIS_ROOM" and not training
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
        if not training and not league and state.badges and load_map(_here(state)).tileset in OUTSIDE_TILESETS and state.money >= cfg.repel_money \
                and not any(state.item_count(ITEM_IDS[i]) for i in REPELS):
            goal = self._buy_goal(state, REPELS, junk, lambda i: cfg.repel_stock, cfg.repel_distance)
            if goal:
                return goal
        if len(state.bag) >= cfg.bag_limit and junk:
            return self._buy_goal(state, HEALING_ITEMS, junk, lambda i: 0)
        return None

    def _buy_goal(self, state: GameState, items, junk: list[str], quantity,
                  distance: int | None = None) -> Goal | None:
        """Aller chez le vendeur le plus proche qui propose l'un des `items` (le premier
        qu'il vend dans l'ordre donné), à `distance` cases au plus."""
        clerks = {}
        for name in map_names():
            for obj in load_map(name).objects:
                sold = [i for i in items if obj.mart and i in obj.mart]
                if sold and name not in clerks:
                    clerks[name] = (obj.name, sold[0])
        found = self._nearest(state, lambda sq: sq.map in clerks, distance)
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

    def training_map(self, state: GameState, species: set[str] | None = None,
                     until: int | None = None) -> str | None:
        """Carte où l'on atteindra le plus vite le niveau `until` (ou l'une des `species`) :
        trajet, puis nombre de rencontres nécessaires, soins compris. Les Pokémon sauvages n'y
        sont pas trop forts. Le choix est gardé tant que le niveau ne change pas."""
        level = max_level(state)
        key = (level, until, species and tuple(sorted(species)), state.last_blackout_map)
        if self._training is None or self._training[0] != key:
            self._training = (key, *self._best_training_map(state, species, until or level + 1))
        return self._training[1]

    def trainer_to_fight(self, state: GameState, until: int) -> RoadTrainer | None:
        """Dresseur de bord de route, moins fort que nous, qui rapproche du niveau `until` plus
        vite que l'herbe (expérience par action, trajet compris). Gardé jusqu'à sa défaite."""
        here, level = Square(_here(state), state.x, state.y), max_level(state)
        if self._rival is not None:
            event, squares = self._rival.event, self._rival.squares
            self._asked[event, here] += 1
            if (here in squares or self._asked[event, here] > SEEK_TRIES) and not state.flag(event):
                self._silent.add(event)              # il aurait dû nous voir : ne pas insister
            elif not state.flag(event) and self._rival_key == (level, until, state.last_blackout_map):
                return self._rival
        self._rival, self._rival_key = None, (level, until, state.last_blackout_map)
        missing = self._missing_exp(state, until)
        grass = self._training[2] if self.training_map(state, until=until) else None
        nav = Navigator.from_state(state)
        away = nav.distances({**(dict.fromkeys(fly_towns(state), FLY_COST) if can_fly(state) else {}), here: 0})
        best = grass / missing if grass else float("inf")
        for trainer in road_trainers():
            team = trainer_team(*trainer.object.trainer)
            distance = min((away[sq] for sq in trainer.squares if sq in away), default=None)
            if distance is None or state.flag(trainer.event) or trainer.event in self._silent \
                    or max(mon.level for mon in team) >= level or nav.hidden(trainer.map, trainer.object):
                continue
            fight = TRAINER_ACTIONS + ENEMY_ACTIONS * len(team)
            rate = (distance + fight) / min(trainer_exp(team), missing)
            if rate < best:
                best, self._rival = rate, trainer
        return self._rival

    @staticmethod
    def _missing_exp(state: GameState, until: int) -> int:
        lead = max(state.party, key=lambda mon: mon.level)
        return max(1, exp_for_level(SPECIES[lead.species].growth_rate, until) - lead.exp)

    def _best_training_map(self, state: GameState, species: set[str] | None,
                           until: int) -> tuple[str | None, float]:
        """La carte, et le coût estimé de l'entraînement en actions."""
        tame = [name for name in map_names() if (wild := load_map(name).wild) and wild.grass_rate
                and not name.startswith("SAFARI_ZONE")          # on n'y combat pas
                and max(lv for lv, _ in wild.grass) <= max_level(state) + 2
                and (species is None or species & {name for _, name in wild.grass})]
        nav = Navigator.from_state(state)
        start = Square(_here(state), state.x, state.y)
        flights = dict.fromkeys(fly_towns(state), FLY_COST) if can_fly(state) else {}
        away = nav.distances({**flights, start: 0})
        nurse = nav.distances(dict.fromkeys(nurse_squares(state, nav), 0))
        lead = max(state.party, key=lambda mon: mon.level)
        missing = self._missing_exp(state, until)
        best = None
        for name in tame:
            squares = [Square(name, *sq) for sq in grass_squares(name) or cave_squares(state, name)]
            reached = [sq for sq in squares if sq in away]
            if not reached:
                continue
            fights = CATCH_TRIES / wild_share(name, species) if species else missing / wild_exp(name)
            heal = min((nurse[sq] for sq in reached if sq in nurse), default=FAR)
            fight = 256 / load_map(name).wild.grass_rate + FIGHT_ACTIONS + 2 * heal * wild_danger(name, lead.types) / FIGHTS_PER_HEAL
            cost = min(away[sq] for sq in reached) + fights * fight
            best = min(best or (cost, name), (cost, name))
        if best:
            return best[1], best[0]
        # Rien d'accessible sans ouvrir une porte : au Manoir, passer d'abord par l'interrupteur.
        grass = {Square(name, *sq) for name in tame for sq in grass_squares(name)}
        return (start.map if nav.reach(start, grass.__contains__)[1] is not None else None), FAR

    @staticmethod
    def _nearest(state: GameState, predicate, distance: int | None = None) -> Square | None:
        nav = Navigator.from_state(state)
        start = Square(_here(state), state.x, state.y)
        path, lever = nav.reach(start, predicate)
        if distance is not None and (lever is not None or (path and len(path) > distance)):
            return None
        if lever is not None:                   # il faudra passer par un interrupteur
            return start
        return path.squares[-1] if path else None
