"""BattleSkill (baseline scriptée) : mène un combat de bout en bout.

- Messages et animations : A (jamais B, qui annulerait une évolution).
- Choix de l'attaque : multiplicateur de type Gen 1 × puissance (STAB, coups critiques,
  tours perdus : skills.moves) × précision × rapport Attaque/Défense (ou Spécial/Spécial selon le type), PP > 0.
- Parc Safari : fuite systématique (pas de capture dans la baseline).
- Fuite : combats sauvages quand l'objectif le demande (`flee_wild`) ou quand le
  Pokémon actif passe sous `flee_below` de ses PV sans objet de soin.
- Soin : Potion (ou mieux) sur le Pokémon actif sous `heal_below` de ses PV, ou dès que le
  plus gros coup déjà reçu de cet adversaire pourrait le mettre K.O. ; jamais si l'objet
  rend moins que ce que l'adversaire reprend, ni si aucune attaque ne touche l'adversaire.
- Changement : quand un remplaçant en forme est nettement mieux placé face à cet adversaire
  (dégâts attendus rapportés à la faiblesse à ses types).
- Capture : si l'objectif donne `catch` (espèce, Ball), la Ball est lancée sur cette espèce.
- K.O. : envoi du remplaçant le mieux placé ; « Use next POKéMON? » → OUI.
- Nouvelle attaque : apprise seulement si elle améliore le jeu d'attaques, tous types adverses
  confondus (skills.moves.coverage), à la place de celle qui manquera le moins.

Décisions et exécution sont séparées : à chaque point de décision (menu principal du
combat, ou liste de l'équipe après un K.O.), le skill demande à une `BattlePolicy` une
action de haut niveau parmi `N_ACTIONS` (attaque, changement, soin, fuite), avec le
masque des actions légales, puis la traduit en boutons. `ScriptedBattlePolicy`
reproduit les règles ci-dessus ; une politique apprise (pokeblue.rl) garde ce contrat.
"""

from __future__ import annotations

from pokeblue.knowledge.gen1_data import (
    ITEM_IDS,
    ITEMS,
    MOVE_IDS,
    MOVES,
    SPECIES,
    SPECIES_IDS,
    is_special_type,
    type_multiplier,
)
from pokeblue.skills.base import BaseSkill, Button, Goal
from pokeblue.skills.menu_reader import Menu, naming_screen, read_menu, screen_text
from pokeblue.skills.menus import bag_button
from pokeblue.skills.moves import move_power, slot_to_forget, worth_learning
from pokeblue.state.game_state import BattleMon, GameState
from pokeblue.state.mode_detector import Mode, detect_mode
from pokeblue.state.screen import Screen

HEALED_HP = {"FULL_RESTORE": 999, "MAX_POTION": 999, "HYPER_POTION": 200, "SUPER_POTION": 50,
             "POTION": 20}               # PV rendus (ItemUseMedicine)
HEALING_ITEMS = ("FULL_RESTORE", "MAX_POTION", "HYPER_POTION", "SUPER_POTION", "POTION")
FIXED_DAMAGE = {"SONICBOOM": 20, "DRAGON_RAGE": 40}
LEVEL_DAMAGE = {"SEISMIC_TOSS", "NIGHT_SHADE"}
STATUS_MOVE_SCORE = 0.1   # une attaque sans dégâts n'est choisie que faute de mieux


MESSAGE_ROW = 12         # première ligne de la boîte de message


def compact(text: str) -> str:
    """Lettres et chiffres seuls, pour comparer un nom affiché à une constante."""
    return "".join(c for c in text.upper() if c.isalnum())


def move_score(move_id: int, user: BattleMon, target: BattleMon) -> float:
    """Dégâts relatifs attendus d'une attaque (pour classer les attaques, pas les prédire)."""
    move = MOVES[move_id]
    if move.power == 0:
        return STATUS_MOVE_SCORE
    mult = type_multiplier(move.type, target.types)
    if mult == 0:
        return 0.0
    accuracy = move.accuracy / 100
    if move.name in FIXED_DAMAGE:
        return FIXED_DAMAGE[move.name] * accuracy
    if move.name in LEVEL_DAMAGE:
        return user.level * accuracy
    if is_special_type(move.type):
        ratio = user.special / max(target.special, 1)
    else:
        ratio = user.attack / max(target.defense, 1)
    return move_power(move_id, user) * mult * accuracy * ratio


def best_move_index(user: BattleMon, target: BattleMon, disabled_slot: int = -1) -> int:
    scores = [
        move_score(m, user, target) if m and pp > 0 and i != disabled_slot else -1.0
        for i, (m, pp) in enumerate(zip(user.moves, user.pp, strict=True))
    ]
    return max(range(len(scores)), key=lambda i: scores[i])


# ── Actions de haut niveau ────────────────────────────────────────────────────

MOVE_ACTIONS = range(0, 4)            # attaque n° 0-3 du Pokémon actif
SWITCH_ACTIONS = range(4, 10)         # envoyer le Pokémon n° 0-5 de l'équipe
HEAL_ACTION = 10                      # meilleur objet de soin sur le Pokémon actif
RUN_ACTION = 11                       # fuir (combat sauvage)
N_ACTIONS = 12
ACTION_NAMES = (*(f"move{i}" for i in MOVE_ACTIONS), *(f"switch{i}" for i in range(6)),
                "heal", "run")
ENOUGH_HEAL = 0.7                     # part des PV perdus qu'un objet doit rendre pour suffire
SWITCH_GAIN = 2.0                     # avantage exigé d'un remplaçant (changer coûte un tour)
SWITCH_MIN_HP = 0.5                   # et part de PV qu'il doit lui rester
HIT_MARGIN = 1.2                      # marge sur le plus gros coup reçu (les dégâts varient)
STALE_DECISION_STEPS = 120            # décision jamais exécutée : on redemande


def matchup(mon, enemy: BattleMon) -> float:
    """À quel point `mon` (de l'équipe ou actif) est bien placé face à l'adversaire : dégâts
    attendus de sa meilleure attaque, divisés par sa faiblesse aux types adverses (supposés
    être ceux de ses attaques : les siennes sont inconnues d'un joueur)."""
    dealt = max((move_score(m, mon, enemy) for m, pp in zip(mon.moves, mon.pp, strict=True) if m and pp),
                default=0.0)
    taken = max(type_multiplier(t, mon.types) for t in enemy.types)
    return dealt * mon.level / max(taken, 0.5)


def healing_item(state: GameState, mon=None) -> int | None:
    """Le moins fort des objets de soin du sac qui rend l'essentiel des PV perdus, sinon le
    plus fort."""
    owned = [i for i in HEALING_ITEMS if state.item_count(ITEM_IDS[i])]
    if not owned:
        return None
    if mon is None:
        mon = state.battle.player if state.battle else next((m for m in state.party if m.hp > 0), None)
    missing = mon.max_hp - mon.hp if mon else 0
    enough = [i for i in owned if HEALED_HP[i] >= ENOUGH_HEAL * missing]
    return ITEM_IDS[enough[-1] if enough else owned[0]]


def has_pp(state: GameState) -> bool:
    """Le Pokémon actif a une attaque utilisable (sinon FIGHT lance Lutte)."""
    battle = state.battle
    return battle is not None and any(
        bool(m) and pp > 0 and i != battle.player_disabled_slot
        for i, (m, pp) in enumerate(zip(battle.player.moves, battle.player.pp, strict=True)))


def action_mask(state: GameState, forced_switch: bool = False) -> list[bool]:
    """Actions légales au point de décision courant.

    `forced_switch` : le Pokémon actif est K.O., seul un changement est possible.
    Sans PP, l'attaque n° 0 reste permise : le jeu lance alors Lutte."""
    mask = [False] * N_ACTIONS
    battle = state.battle
    if battle is None:
        return mask
    active = battle.player_party_index
    for i, mon in enumerate(state.party[:6]):
        if i != active and mon.hp > 0:
            mask[SWITCH_ACTIONS[i]] = True
    if forced_switch:
        if not any(mask):            # aucun remplaçant : le jeu ne demandera rien
            mask[SWITCH_ACTIONS[0]] = True
        return mask
    player = battle.player
    usable = [bool(m) and pp > 0 and i != battle.player_disabled_slot
              for i, (m, pp) in enumerate(zip(player.moves, player.pp, strict=True))]
    if any(usable):
        for i in MOVE_ACTIONS:
            mask[i] = usable[i]
    else:
        mask[0] = True
    if player.max_hp and player.hp < player.max_hp and healing_item(state) is not None:
        mask[HEAL_ACTION] = True
    if battle.is_wild:
        mask[RUN_ACTION] = True
    return mask


class BattlePolicy:
    """Choisit une action de haut niveau ; `None` : pas encore de réponse (le skill
    attend, sans presser de bouton). `goal` porte les seuils de la stratégie."""

    def decide(self, state: GameState, mask: list[bool], goal: Goal | None,
               forced_switch: bool) -> int | None:
        raise NotImplementedError

    def start_battle(self) -> None:
        """Début d'un combat (mémoire d'une politique apprise remise à zéro)."""

    def observe(self, state: GameState) -> None:
        """Chaque état du combat, décision ou non (ex. attaques adverses révélées)."""


class ScriptedBattlePolicy(BattlePolicy):
    """Règles de la baseline (voir le docstring du module)."""

    def __init__(self) -> None:
        self.start_battle()

    def start_battle(self) -> None:
        self.hits: dict[tuple[int, int], int] = {}   # adversaire → plus gros coup reçu
        self._last: tuple | None = None              # (adversaire, Pokémon actif, PV)

    def observe(self, state: GameState) -> None:
        battle = state.battle
        if battle is None:
            return
        foe = (battle.enemy.species, battle.enemy.level)
        now = (foe, battle.player_party_index, battle.player.hp)
        if self._last is not None and self._last[:2] == now[:2] and now[2] < self._last[2]:
            self.hits[foe] = max(self.hits.get(foe, 0), self._last[2] - now[2])
        self._last = now

    def decide(self, state: GameState, mask: list[bool], goal: Goal | None,
               forced_switch: bool) -> int | None:
        battle = state.battle
        if forced_switch:
            return max((a for a in SWITCH_ACTIONS if mask[a]),
                       key=lambda a: self._place(state, a - SWITCH_ACTIONS[0]))
        if mask[HEAL_ACTION] and self._wants_heal(state, goal):
            return HEAL_ACTION
        if mask[RUN_ACTION] and self._wants_flee(state, goal):
            return RUN_ACTION
        if battle.enemy.species:
            rest = [a for a in SWITCH_ACTIONS if mask[a]
                    and state.party[a - SWITCH_ACTIONS[0]].hp_fraction >= SWITCH_MIN_HP]
            other = max(rest, key=lambda a: self._place(state, a - SWITCH_ACTIONS[0]), default=None)
            if other is not None and self._place(state, other - SWITCH_ACTIONS[0]) \
                    > SWITCH_GAIN * matchup(battle.player, battle.enemy):
                return other
        best = best_move_index(battle.player, battle.enemy, battle.player_disabled_slot)
        return best if mask[best] else next(a for a in MOVE_ACTIONS if mask[a])

    @staticmethod
    def _place(state: GameState, index: int) -> float:
        return matchup(state.party[index], state.battle.enemy) if index < len(state.party) else 0.0

    @staticmethod
    def _wants_flee(state: GameState, goal: Goal | None) -> bool:
        if goal is None:
            return False
        mon = state.battle.player
        low = mon.max_hp and mon.hp / mon.max_hp < goal.get("flee_below", 0.0)
        return bool(goal.get("flee_wild") or low)

    def _wants_heal(self, state: GameState, goal: Goal | None) -> bool:
        threshold = goal.get("heal_below", 0.3) if goal else 0.3
        mon, enemy = state.battle.player, state.battle.enemy
        hit = self.hits.get((enemy.species, enemy.level), 0)
        item = healing_item(state)
        if not mon.max_hp or item is None:
            return False
        if not any(move_score(m, mon, enemy) for m, pp in zip(mon.moves, mon.pp, strict=True) if m and pp):
            return False                 # plus rien ne touche l'adversaire : ne pas faire durer
        restored = min(mon.max_hp - mon.hp, HEALED_HP[ITEMS[item]])
        return restored > hit and mon.hp < max(threshold * mon.max_hp, HIT_MARGIN * hit)


class BattleSkill(BaseSkill):
    name = "battle"
    budget_steps = 3000

    def __init__(self, policy: BattlePolicy | None = None) -> None:
        super().__init__()
        self.policy = policy or ScriptedBattlePolicy()

    def start(self, goal: Goal, state: GameState) -> None:
        super().start(goal, state)
        self.pending_heal = False        # menu principal → sac pour se soigner
        self.heal_on_active = False      # objet choisi : la cible est le Pokémon actif
        self.throwing: int | None = None # Ball à lancer, sac ouvert pour cela
        self.learning = 0                # attaque que le jeu propose d'apprendre…
        self.learner: int | None = None  # … et à qui (place dans l'équipe)
        self.decision: int | None = None # action de haut niveau en cours d'exécution
        self.played = False              # animation de combat vue depuis la décision
        self.decided_at = 0
        self.decisions = 0               # points de décision rencontrés
        self.policy.start_battle()

    # ── Décision ──────────────────────────────────────────────────────────────

    def _decide(self, state: GameState, forced_switch: bool = False,
                moves_only: bool = False) -> int | None:
        mask = action_mask(state, forced_switch)
        if moves_only:                   # menu des attaques ouvert par le jeu lui-même
            mask = [ok and a in MOVE_ACTIONS for a, ok in enumerate(mask)]
            mask[0] = mask[0] or not any(mask)
        action = self.policy.decide(state, mask, self.goal, forced_switch)
        if action is not None:
            self.decision, self.played, self.decided_at = action, False, self.steps
            self.decisions += 1
        return action

    def _fresh_decision(self) -> int | None:
        """Décision encore à exécuter : une animation de combat depuis qu'elle a été
        prise signifie que le tour est passé (attaque, Lutte, sommeil, fuite ratée,
        soin, changement), elle est alors périmée."""
        if self.played or self.steps - self.decided_at > STALE_DECISION_STEPS:
            self.decision = None
        return self.decision

    def _act(self, state: GameState) -> Button | None:
        self.policy.observe(state)
        mode = detect_mode(state)
        if mode is Mode.TRANSITION:
            return None
        if mode is Mode.BATTLE_ANIM or mode is Mode.DIALOG:
            if self.decision is not None:
                self.played = True
            # Le soin a eu lieu (message) : la liste suivante ne sera plus pour lui.
            # Pas avant : un A pressé pendant l'affichage du texte est ignoré par le jeu.
            self.heal_on_active = False
            self._note_learner(state)
            return "a"
        screen = Screen(state.tilemap)
        if naming_screen(screen):
            return "start"
        menu = read_menu(screen)
        if menu is None:
            return "a"
        if mode is Mode.BATTLE_MOVE_MENU and state.battle:
            return self._move_menu(state, menu)
        return self._menu(state, screen, menu)

    def _move_menu(self, state: GameState, menu: Menu) -> Button | None:
        if self._fresh_decision() is None and self._decide(state, moves_only=True) is None:
            return None
        if self.decision not in MOVE_ACTIONS:
            return "b"                   # autre décision : retour au menu principal
        return menu.press_towards(self.decision)

    def _menu(self, state: GameState, screen: Screen, menu: Menu) -> Button | None:
        text = screen_text(screen).upper()
        if menu.index_of("YES") >= 0 and menu.index_of("NO") >= 0:
            return self._yes_no(state, text, menu)
        if screen.contains_text("FIGHT"):
            return self._main_menu(state, screen)
        if screen.contains_text("THROW ROCK"):       # Parc Safari : on ne fait que passer
            return self._grid_move(screen, self._word_positions(screen, ("RUN",)).get("RUN"))
        if menu.index_of("SWITCH") >= 0:            # sous-menu d'un Pokémon de l'équipe
            return menu.press_towards(menu.index_of("SWITCH"))
        if "FORGOTTEN" in text and state.battle:    # quelle attaque oublier ?
            # L'expérience se partage : celui qui apprend n'est pas toujours au combat. La
            # liste affiche ses attaques.
            shown = [compact(option.text) for option in menu.options]
            learner = next((mon for mon in state.party
                            if [compact(MOVES[m].name) for m in mon.moves if m] == shown), None)
            if learner is None or not worth_learning(learner, self.learning):
                return "b"               # « Abandon learning? » → OUI
            return menu.press_towards(slot_to_forget(learner, self.learning))
        if menu.cursor_x == 0 and state.party and self.throwing is None:       # liste de l'équipe
            return self._choose_party_member(state, menu)
        if self.throwing is not None:
            if not state.item_count(self.throwing):
                return "b"
            return bag_button(menu, state, self.throwing)
        if self.pending_heal:                         # sac ouvert pour se soigner
            item = healing_item(state)
            if item is not None:
                button = bag_button(menu, state, item)    # la liste défile par 4
                if button == "a":
                    self.pending_heal, self.heal_on_active = False, True
                return button
        return "b"

    def _note_learner(self, state: GameState) -> None:
        """« CHARIZARD is trying to learn… » : le nom de celui qui apprend, lu dans le message."""
        text = compact("".join(Screen(state.tilemap).text_rows(" ")[MESSAGE_ROW:]))
        if "TRYINGTOLEARN" in text or text.endswith("IS"):
            self.learner = next((i for i, mon in enumerate(state.party) if mon.species in SPECIES
                                 and text.startswith(compact(SPECIES[mon.species].name))), self.learner)

    def _yes_no(self, state: GameState, text: str, menu: Menu) -> Button:
        no = menu.index_of("NO")
        if "NICKNAME" in text:
            return menu.press_towards(no)
        if "CHANGE" in text:
            # Style Alterné : « Will <joueur> change POKéMON? » après un K.O. adverse. On
            # garde le Pokémon actif ; OUI ouvrait une liste qu'aucune décision n'attend.
            return menu.press_towards(no)
        if "MAKE ROOM" in text or "DELETE AN OLDER MOVE" in text:
            learn = self._new_move(text)
            learner = state.party[self.learner] if self.learner is not None else state.battle and state.battle.player
            worth = learn is not None and learner and worth_learning(learner, learn)
            self.learning = learn or 0
            return menu.press_towards(menu.index_of("YES") if worth else no)
        return menu.press_towards(menu.index_of("YES"))   # Use next POKéMON?, abandonner…

    @staticmethod
    def _word_positions(screen: Screen, words) -> dict[str, tuple[int, int]]:
        """Position du curseur devant chaque option d'un menu en grille."""
        positions = {}
        for word in words:
            for y, row in enumerate(screen.text_rows(" ")):
                x = row.find(word)
                if x >= 0:
                    positions[word] = (x - 1, y)
        return positions

    @staticmethod
    def _grid_move(screen: Screen, target: tuple[int, int] | None) -> Button:
        if target is None or not screen.cursor_positions():
            return "a"
        cx, cy = screen.cursor_positions()[0]
        tx, ty = target
        if (cx, cy) == (tx, ty):
            return "a"
        if cy != ty:
            return "down" if ty > cy else "up"
        return "right" if tx > cx else "left"

    def _main_menu(self, state: GameState, screen: Screen) -> Button | None:
        positions = self._word_positions(screen, ("FIGHT", "ITEM", "RUN"))
        if len(positions) < 3 or not screen.cursor_positions():
            return "a"
        positions["PKMN"] = (positions["RUN"][0], positions["FIGHT"][1])
        if state.battle is None:
            return "a"
        species, ball = (self.goal.get("catch") if self.goal else None) or (None, None)
        self.throwing = None
        wanted = (species,) if isinstance(species, str) else species or ()
        balls = (ball,) if isinstance(ball, str) else ball or ()
        ball = next((ITEM_IDS[b] for b in balls if state.item_count(ITEM_IDS[b])), None)
        if ball and state.battle.enemy.species in {SPECIES_IDS[s] for s in wanted}:
            self.throwing = ball
            return self._grid_move(screen, positions["ITEM"])
        if self._fresh_decision() is not None and not action_mask(state)[self.decision]:
            self.decision = None         # devenue illégale (dresseur, plus de PP…)
        if self.decision is None and self._decide(state) is None:
            return None                  # politique externe : on attend sa réponse
        decision = self.decision
        if decision == HEAL_ACTION:
            target = "ITEM"
            self.pending_heal = True
        elif decision == RUN_ACTION:
            target = "RUN"
        elif decision in SWITCH_ACTIONS:
            target = "PKMN"
        else:
            target = "FIGHT"
        return self._grid_move(screen, positions[target])

    def _choose_party_member(self, state: GameState, menu: Menu) -> Button | None:
        current = menu.cursor_y // 2
        active = state.battle.player_party_index if state.battle else -1
        candidates = [i for i, mon in enumerate(state.party) if mon.hp > 0]
        if self.heal_on_active or not candidates:
            target = active if active >= 0 else current
        else:
            if not any(i != active for i in candidates):
                return "b"               # aucun remplaçant possible : refermer la liste
            # K.O. : remplaçant imposé, demandé à la politique.
            if self._fresh_decision() not in SWITCH_ACTIONS \
                    and self._decide(state, forced_switch=True) is None:
                return None
            target = self.decision - SWITCH_ACTIONS[0]
            if target not in candidates or target == active:
                target = next(i for i in candidates if i != active)
        if current == target:
            return "a"
        return "down" if target > current else "up"

    # ── Apprentissage d'attaques ──────────────────────────────────────────────

    @staticmethod
    def _new_move(text: str) -> int | None:
        compact = text.replace(" ", "_")
        found = [mid for name, mid in MOVE_IDS.items() if name in compact or name.replace("_", "") in text.replace(" ", "")]
        return max(found, key=lambda m: len(MOVES[m].name)) if found else None

    def _succeeded(self, state: GameState) -> bool:
        return state.battle is None and detect_mode(state) is Mode.OVERWORLD
