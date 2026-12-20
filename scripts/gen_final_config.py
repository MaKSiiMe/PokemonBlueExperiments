"""Génère configs/train/battle-final.yaml : le run final du combat (tout le jeu).

Banques : parties de la baseline (3 starters, badges 0-3) + fin de jeu forgée
(arènes 5-8, Conseil 4, Champion ; à PV pleins et « fatigués »). Banc à trois volets :
début de partie, Ligue à PV pleins, Ligue fatiguée. La récompense vient de la
variante gagnante de la comparaison (`--reward v2|v2-norm|v3|v3-bc`).

    PYTHONPATH=src python scripts/gen_final_config.py --reward v3
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from gen_compare_configs import TEST_SEEDS, TRAIN_SEEDS, VARIANTS

FORGED_TRAIN = list(range(100, 140)) + list(range(150, 190))
LEAGUE_TEST = list(range(140, 148))
FATIGUE_TEST = list(range(190, 200))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reward", default="v2-norm", choices=sorted(VARIANTS))
    p.add_argument("--total-timesteps", type=int, default=2_000_000)
    args = p.parse_args()
    variant = VARIANTS[args.reward]
    cfg = yaml.safe_load(Path("configs/train/battle.yaml").read_text(encoding="utf-8"))
    cfg.update(name=f"battle-final-{args.reward}", total_timesteps=args.total_timesteps,
               checkpoint_every=100_000, n_envs=20, normalize_reward=variant["normalize_reward"])
    cfg["env"]["bank"] = ["data/battles/baseline", "data/battles/forged"]
    cfg["env"]["seeds"] = TRAIN_SEEDS + FORGED_TRAIN
    cfg["env"].pop("badges", None)
    cfg["env"]["milestone_weights"] = {"forged": 6.0}   # ~840 départs forgés sur ~7 800
    if "reward" in variant:
        cfg["env"]["reward"] = copy.deepcopy(variant["reward"])
    if "bc" in variant:
        cfg["bc"] = copy.deepcopy(variant["bc"])
    cfg["bench"] = {
        "every": 250_000, "episodes": 300, "seeds": TEST_SEEDS, "workers": 4, "seed": 0,
        "suites": [
            {"name": "ligue", "bank": "data/battles/forged", "seeds": LEAGUE_TEST, "episodes": 120},
            {"name": "ligue_fatiguee", "bank": "data/battles/forged", "seeds": FATIGUE_TEST,
             "episodes": 100},
        ],
    }
    header = ("# Run final du combat (tout le jeu). Fichier généré par scripts/gen_final_config.py\n"
              f"# (récompense : {args.reward}). Après le run : pokeblue league-bench sur best.zip.\n")
    out = Path("configs/train/battle-final.yaml")
    out.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                   encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
