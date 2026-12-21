"""Génère les configs du pilote « Ligue seule » (nuit du 20-21/12).

Deux entraînements courts sur les seules banques forgées (Conseil 4, Champion, arènes
5-8, à PV pleins et fatigués), avec et sans imitation de la baseline. Juges : bancs de
Ligue (lots 140-147 et 190-199) puis `league-bench` enchaîné, contre le script.

    PYTHONPATH=src python scripts/gen_pilot_configs.py
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def main() -> None:
    base = yaml.safe_load(Path("configs/train/battle.yaml").read_text(encoding="utf-8"))
    base.update(out="runs/night", total_timesteps=150_000, checkpoint_every=50_000, n_envs=20,
                normalize_reward=True)
    game = base["env"]
    game["bank"] = "data/battles/forged"
    game["seeds"] = list(range(100, 140)) + list(range(150, 190))
    game.pop("badges", None)
    base["bench"] = {
        "every": 50_000, "episodes": 120, "seeds": list(range(140, 148)), "workers": 4, "seed": 0,
        "suites": [{"name": "ligue_fatiguee", "bank": "data/battles/forged",
                    "seeds": list(range(190, 200)), "episodes": 100}],
    }
    for name, bc in (("pilot-bc", {"episodes": 800, "epochs": 20, "workers": 6}),
                     ("pilot-nobc", None)):
        cfg = copy.deepcopy(base)
        cfg["name"] = name
        if bc:
            cfg["bc"] = bc
        Path(f"configs/train/{name}.yaml").write_text(
            f"# Pilote de la nuit du 20-21/12 : combat appris sur la Ligue seule ({name}).\n"
            + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    # pilot-rev : pilot-bc + attaques adverses révélées (seule différence).
    cfg = copy.deepcopy(base)
    cfg["name"] = "pilot-rev"
    cfg["bc"] = {"episodes": 800, "epochs": 20, "workers": 6}
    cfg["env"]["revealed_moves"] = True
    Path("configs/train/pilot-rev.yaml").write_text(
        "# Pilote de la nuit du 20-21/12 : pilot-bc + attaques adverses révélées.\n"
        + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    # pilot-bcv : imitation de la politique ET de la valeur, puis PPO prudent (le PPO
    # standard dégradait l'imitation : 38 % → 34 % au banc de Ligue).
    cfg = copy.deepcopy(base)
    cfg["name"] = "pilot-bcv"
    cfg["bc"] = {"episodes": 800, "epochs": 20, "workers": 6, "value": True}
    cfg["ppo"].update(learning_rate=5e-5, clip_range=0.1, n_epochs=5, ent_coef=0.001)
    Path("configs/train/pilot-bcv.yaml").write_text(
        "# Pilote de la nuit du 21/12 : imitation politique + valeur, PPO prudent.\n"
        + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
