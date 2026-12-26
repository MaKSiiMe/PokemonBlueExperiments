"""Politique de combat apprise, au contrat de `skills.battle.BattlePolicy`.

Se branche dans BattleSkill (donc dans l'orchestrateur) à la place de
ScriptedBattlePolicy : `pokeblue eval --battle-policy runs/battle/<nom>/best.zip`.
L'inférence tourne sur CPU : un petit MLP, une décision toutes les dizaines d'actions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pokeblue.rl.features import OBS_SIZE, RevealedMoves, encode, encode_with_revealed
from pokeblue.skills.battle import BattlePolicy


class LearnedBattlePolicy(BattlePolicy):
    def __init__(self, model, deterministic: bool = True) -> None:
        self.model = model
        self.deterministic = deterministic
        # Modèle entraîné avec les attaques adverses révélées : observation plus longue.
        self.revealed = (RevealedMoves() if model.observation_space.shape[0] > OBS_SIZE
                         else None)

    def start_battle(self) -> None:
        if self.revealed is not None:
            self.revealed = RevealedMoves()

    def observe(self, state) -> None:
        if self.revealed is not None:
            self.revealed.observe(state)

    def decide(self, state, mask, goal, forced_switch):
        flee = bool(goal and goal.get("flee_wild"))
        if self.revealed is not None:
            obs = encode_with_revealed(state, forced_switch, flee, self.revealed)
        else:
            obs = encode(state, forced_switch, flee)
        action, _ = self.model.predict(obs, action_masks=np.asarray(mask, dtype=bool),
                                       deterministic=self.deterministic)
        return int(action)


def load_battle_policy(path: str | Path, device: str = "cpu") -> LearnedBattlePolicy:
    from sb3_contrib import MaskablePPO

    return LearnedBattlePolicy(MaskablePPO.load(str(path), device=device))
