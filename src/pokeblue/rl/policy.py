"""Politique de combat apprise, au contrat de `skills.battle.BattlePolicy`.

Se branche dans BattleSkill (donc dans l'orchestrateur) à la place de
ScriptedBattlePolicy : `pokeblue eval --battle-policy runs/battle/<nom>/best.zip`.
L'inférence tourne sur CPU : un petit MLP, une décision toutes les dizaines d'actions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pokeblue.rl.features import encode
from pokeblue.skills.battle import BattlePolicy


class LearnedBattlePolicy(BattlePolicy):
    def __init__(self, model, deterministic: bool = True) -> None:
        self.model = model
        self.deterministic = deterministic

    def decide(self, state, mask, goal, forced_switch):
        obs = encode(state, forced_switch, bool(goal and goal.get("flee_wild")))
        action, _ = self.model.predict(obs, action_masks=np.asarray(mask, dtype=bool),
                                       deterministic=self.deterministic)
        return int(action)


def load_battle_policy(path: str | Path, device: str = "cpu") -> LearnedBattlePolicy:
    from sb3_contrib import MaskablePPO

    return LearnedBattlePolicy(MaskablePPO.load(str(path), device=device))
