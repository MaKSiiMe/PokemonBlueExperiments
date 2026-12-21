"""BattleEnv : un combat Gen 1 réel (PyBoy), joué décision par décision.

Un épisode = un combat, tiré de la banque de départs (pokeblue.rl.bank). Une action
n'est pas un bouton : c'est une décision de haut niveau (`skills.battle.N_ACTIONS` :
attaque 0-3, changement vers le Pokémon 0-5, soin, fuite). Le BattleSkill de la
baseline l'exécute dans les menus (et gère seul les messages, l'apprentissage
d'attaques, les évolutions) jusqu'au point de décision suivant : menu principal du
combat, ou choix du remplaçant après un K.O. L'agent apprend donc la tactique, pas la
lecture des menus, et le modèle obtenu se branche tel quel dans l'orchestrateur.

Récompense (RewardConfig) : dégâts infligés et subis (fractions de PV), K.O. de part
et d'autre, petite pénalité par décision, puis issue du combat (victoire, défaite,
fuite). Quand l'objectif tiré pour l'épisode demande de fuir (comme `flee_wild` de
la stratégie, visible dans l'observation), une fuite vaut `escape_when_asked` et une
victoire `win_when_flee_asked` (négatif : le combat a coûté du temps) ; sinon une
fuite vaut `escape`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

from pokeblue.emulator.core import TICKS_PER_ACTION, Emulator
from pokeblue.knowledge.gen1_data import ITEM_IDS
from pokeblue.rl.bank import BankEntry, BattleBank
from pokeblue.rl.features import (
    OBS_SIZE,
    REVEALED_SIZE,
    RevealedMoves,
    encode,
    encode_with_revealed,
)
from pokeblue.skills.base import Goal
from pokeblue.skills.battle import HEALING_ITEMS, N_ACTIONS, BattlePolicy, BattleSkill
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import GameState


def healing_items(state: GameState) -> int:
    return sum(state.item_count(ITEM_IDS[i]) for i in HEALING_ITEMS)


def fast_options(options: int) -> int:
    """wOptions d'un joueur pressé : animations de combat coupées (BIT_BATTLE_ANIMATION
    à 1 = « OFF » dans le menu Options) et texte rapide. Réglages accessibles à tout
    joueur ; l'observation, lue en RAM, n'en dépend pas."""
    options |= 1 << sym.BIT_BATTLE_ANIMATION
    return (options & ~sym.TEXT_DELAY_MASK & 0xFF) | sym.TEXT_DELAY_FAST


class ExternalPolicy(BattlePolicy):
    """Politique pilotée de l'extérieur : sans action fournie, elle enregistre la
    demande (masque, remplaçant imposé) et répond None, ce qui met le skill en pause."""

    def __init__(self) -> None:
        self.action: int | None = None
        self.request: tuple[list[bool], bool] | None = None
        self.illegal = 0

    def decide(self, state, mask, goal, forced_switch):
        if self.action is None:
            self.request = (mask, forced_switch)
            return None
        action, self.action, self.request = self.action, None, None
        if not mask[action]:                 # masque ignoré : première action légale
            self.illegal += 1
            action = next(a for a, ok in enumerate(mask) if ok)
        return action


@dataclass
class RewardConfig:
    win: float = 1.0
    loss: float = -1.0
    escape: float = -0.1           # fuite non demandée
    escape_when_asked: float = 0.5
    win_when_flee_asked: float = -0.3   # gagner quand on devait fuir : temps perdu
    enemy_ko: float = 0.2
    own_ko: float = -0.3
    damage_dealt: float = 0.3      # par PV adverse entier retiré
    damage_taken: float = 0.3      # par fraction des PV de l'équipe perdue
    step: float = -0.005           # par décision : abréger les combats
    item_used: float = -0.15       # par objet de soin consommé (une Potion coûte 300 ¥)
    action_cost: float = 0.0       # par action émulateur (temps de jeu ; v3 : -1/90)


@dataclass
class BattleEnvConfig:
    rom: str = "ROMs/PokemonBlue.gb"
    bank: str | list[str] = "data/battles/baseline"   # une banque ou plusieurs
    seeds: list[int] | None = None          # graines de partie retenues (None : toutes)
    kinds: tuple[str, ...] = ("wild", "trainer")
    badges: list[int] | None = None         # badges au début du combat (None : tous)
    trainer_weight: float = 3.0
    milestone_weights: dict[str, float] | None = None   # ex. {"forged": 8} (BattleBank.sample)
    flee_prob: float = 0.3                  # part des épisodes où la fuite est demandée
    max_actions: int = 4000                 # actions émulateur par combat (troncature)
    fast_options: bool = True               # animations coupées, texte rapide (vitesse)
    revealed_moves: bool = False            # observation : attaques adverses déjà vues
    reward: RewardConfig = field(default_factory=RewardConfig)

    @classmethod
    def from_dict(cls, raw: dict) -> BattleEnvConfig:
        raw = dict(raw)
        reward = RewardConfig(**raw.pop("reward", {}))
        if "kinds" in raw:
            raw["kinds"] = tuple(raw["kinds"])
        return cls(**raw, reward=reward)


class BattleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: BattleEnvConfig | None = None, seed: int = 0,
                 bank: BattleBank | None = None) -> None:
        super().__init__()
        self.config = config or BattleEnvConfig()
        size = OBS_SIZE + (REVEALED_SIZE if self.config.revealed_moves else 0)
        self.observation_space = gym.spaces.Box(-1.0, 2.0, (size,), dtype=np.float32)
        self.revealed = RevealedMoves()
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.bank = bank or BattleBank.load(self.config.bank, self.config.seeds, self.config.kinds,
                                           self.config.badges)
        self.rng = random.Random(seed)
        self.emu: Emulator | None = None
        self.policy = ExternalPolicy()
        self.skill = BattleSkill(self.policy)
        self.state: GameState | None = None
        self.entry: BankEntry | None = None
        self.flee_asked = False
        self.actions = 0
        self.decisions = 0
        self.outcome: str | None = None

    # ── API gymnasium ─────────────────────────────────────────────────────────

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = random.Random(seed)
        if self.emu is None:
            self.emu = Emulator(self.config.rom)
        options = options or {}
        for _ in range(20):                  # un départ sans point de décision est retiré
            self.entry = options.get("entry") or self.bank.sample(
                self.rng, self.config.trainer_weight, self.config.milestone_weights)
            self.flee_asked = options.get("flee_asked", self.entry.kind == "wild"
                                          and self.rng.random() < self.config.flee_prob)
            self.emu.load_state(self.entry.load())
            if self.config.fast_options:
                self.emu.write(sym.W_OPTIONS, fast_options(self.emu.pyboy.memory[sym.W_OPTIONS]))
            self.policy = ExternalPolicy()
            self.skill = BattleSkill(self.policy)
            self.state = self._read()
            self.skill.start(self.goal, self.state)
            self.actions, self.decisions, self.outcome = 0, 0, None
            self._lost = False
            self.last_battle: GameState | None = None
            self.revealed = RevealedMoves()
            self.items_used = 0
            self.pending = 0.0
            if self._advance() and self.outcome is None:
                return self._obs(), self._info()
            if "entry" in options:
                break
        raise RuntimeError(f"départ sans point de décision : {self.entry.path if self.entry else '?'}")

    def step(self, action: int):
        if self.policy.request is None:
            raise RuntimeError("step() sans point de décision en attente : appeler reset()")
        self.policy.action = int(action)
        self.decisions += 1
        self.pending = 0.0
        decided = self._advance()
        reward = self.config.reward.step + self.pending
        terminated = self.outcome is not None
        truncated = not decided and not terminated
        if terminated:
            reward += self._outcome_reward()
        return self._obs(), reward, terminated, truncated, self._info()

    def action_masks(self) -> np.ndarray:
        if self.policy.request is None:
            return np.ones(N_ACTIONS, dtype=bool)
        return np.asarray(self.policy.request[0], dtype=bool)

    def close(self) -> None:
        if self.emu is not None:
            self.emu.close()
            self.emu = None

    # ── Boucle interne ────────────────────────────────────────────────────────

    @property
    def goal(self) -> Goal:
        """Objectif transmis au skill (et donc à une politique scriptée ou apprise)."""
        return Goal("battle", {"flee_wild": self.flee_asked, "heal_below": 0.25,
                               "flee_below": 0.25})

    @property
    def forced_switch(self) -> bool:
        return bool(self.policy.request and self.policy.request[1])

    def _read(self) -> GameState:
        return GameState.from_memory(self.emu.snapshot())

    def _advance(self) -> bool:
        """Fait avancer le jeu jusqu'au prochain point de décision (True), à la fin
        du combat (False, `outcome` renseigné) ou au budget d'actions (False).

        La RAM est lue à chaque action : dégâts et K.O. sont cumulés exactement dans
        `self.pending`, entre deux états consécutifs du combat."""
        while self.actions < self.config.max_actions:
            state = self._read()
            self.state = state
            if self.config.revealed_moves:
                self.revealed.observe(state)
            if state.battle is not None:
                if self.last_battle is not None:
                    self.pending += self._transition_reward(self.last_battle, state)
                self.last_battle = state
            if state.all_fainted:
                self._lost = True
            if state.battle is None or self._lost:
                self.outcome = self._outcome()
                return False
            button = self.skill.act(state)
            if self.policy.request is not None:
                return True
            if button:
                self.emu.act(button)
            else:
                self.emu.tick(TICKS_PER_ACTION)
            self.actions += 1
            self.pending += self.config.reward.action_cost
        return False

    def _outcome(self) -> str:
        if self._lost:
            return "loss"
        last = self.last_battle.battle.enemy if self.last_battle else None
        return "win" if last is not None and last.hp == 0 else "escape"

    @staticmethod
    def _player_hp(state: GameState) -> list[tuple[int, int, int]]:
        """(espèce, PV, PV max) de chaque Pokémon de l'équipe, PV du combat pour l'actif."""
        battle = state.battle
        out = []
        for i, mon in enumerate(state.party):
            hp = battle.player.hp if battle and i == battle.player_party_index \
                and battle.player.species == mon.species else mon.hp
            out.append((mon.species, hp, mon.max_hp))
        return out

    def _transition_reward(self, prev: GameState, cur: GameState) -> float:
        r = self.config.reward
        reward = 0.0
        pe, ce = prev.battle.enemy, cur.battle.enemy
        if (pe.species, pe.level, pe.max_hp) == (ce.species, ce.level, ce.max_hp) and pe.max_hp:
            reward += r.damage_dealt * (pe.hp - ce.hp) / pe.max_hp
            if pe.hp > 0 and ce.hp == 0:
                reward += r.enemy_ko
        used = healing_items(prev) - healing_items(cur)
        if used > 0:
            reward += r.item_used * used
            self.items_used += used
        before, after = self._player_hp(prev), self._player_hp(cur)
        if len(before) == len(after):
            total = max(sum(m for _, _, m in before), 1)
            for (s0, h0, _), (s1, h1, _) in zip(before, after, strict=True):
                if s0 != s1:
                    continue
                reward -= r.damage_taken * (h0 - h1) / total
                if h0 > 0 and h1 == 0:
                    reward += r.own_ko
        return reward

    def _outcome_reward(self) -> float:
        r = self.config.reward
        if self.outcome == "win":
            return r.win_when_flee_asked if self.flee_asked else r.win
        if self.outcome == "loss":
            return r.loss
        return r.escape_when_asked if self.flee_asked else r.escape

    def _obs(self) -> np.ndarray:
        if self.config.revealed_moves:
            return encode_with_revealed(self.state, self.forced_switch, self.flee_asked,
                                        self.revealed)
        return encode(self.state, self.forced_switch, self.flee_asked)

    def _info(self) -> dict:
        info = {"decisions": self.decisions, "actions": self.actions,
                "kind": self.entry.kind if self.entry else None}
        if self.outcome is not None:
            info["outcome"] = self.outcome
            info["party_hp"] = self.state.party_hp / max(self.state.party_max_hp, 1)
            info["items_used"] = self.items_used
        return info
