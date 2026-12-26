"""Génère configs/train/compare/*.yaml : comparaison des récompenses du combat.

4 variantes × 2 graines × 75 000 décisions, sur toute la banque (3 starters) :
    v2       récompense actuelle (référence)
    v2-norm  + récompense normalisée (VecNormalize)
    v3       une seule monnaie (1 unité = un aller-retour au Centre, 90 actions ; poids
             issus de scripts/calibrate_battle_rewards.py), normalisée
    v3-bc    v3 + départ par imitation de la baseline (3 000 combats)

    PYTHONPATH=src python scripts/gen_compare_configs.py
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

TRAIN_SEEDS = list(range(10)) + list(range(12, 40))
TEST_SEEDS = [10, 11] + list(range(40, 48))
V3 = {"win": 1.0, "loss": -42.0, "escape": -1.0, "escape_when_asked": 0.5,
      "win_when_flee_asked": -0.3, "enemy_ko": 0.2, "own_ko": -0.3, "damage_dealt": 0.3,
      "damage_taken": 1.0, "step": 0.0, "item_used": -14.0, "action_cost": -0.0111}
VARIANTS = {
    "v2": {"normalize_reward": False},
    "v2-norm": {"normalize_reward": True},
    "v3": {"normalize_reward": True, "reward": V3},
    "v3-bc": {"normalize_reward": True, "reward": V3,
              "bc": {"episodes": 3000, "epochs": 20, "workers": 6}},
    # Retenue pour le run final (20/12) : la comparaison ne départage pas les poids en
    # début de partie ; v3 n'utilise plus aucun objet (coût calibré sur l'argent du début
    # de partie), nuisible à la Ligue ; l'imitation (98 %) part du niveau de la baseline.
    "v2-norm-bc": {"normalize_reward": True,
                   "bc": {"episodes": 3000, "epochs": 20, "workers": 6}},
}
COMPARED = ("v2", "v2-norm", "v3", "v3-bc")


def main() -> None:
    base = yaml.safe_load(Path("configs/train/battle.yaml").read_text(encoding="utf-8"))
    base.update(total_timesteps=75_000, checkpoint_every=75_000, n_envs=20, out="runs/compare")
    base["env"]["seeds"] = TRAIN_SEEDS
    base["env"].pop("badges", None)
    base["bench"] = {"every": 75_000, "episodes": 300, "seeds": TEST_SEEDS, "workers": 4, "seed": 0}
    out = Path("configs/train/compare")
    out.mkdir(parents=True, exist_ok=True)
    for name in COMPARED:
        variant = VARIANTS[name]
        for seed in (0, 1):
            cfg = copy.deepcopy(base)
            cfg.update(name=f"cmp-{name}-s{seed}", seed=seed,
                       normalize_reward=variant["normalize_reward"])
            if "reward" in variant:
                cfg["env"]["reward"] = variant["reward"]
            if "bc" in variant:
                cfg["bc"] = variant["bc"]
            header = (f"# Comparaison des récompenses (20/12) : variante {name}, graine {seed}.\n"
                      "# Fichier généré par scripts/gen_compare_configs.py.\n")
            (out / f"{name}-s{seed}.yaml").write_text(
                header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
