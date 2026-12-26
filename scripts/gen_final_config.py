"""Génère configs/train/battle-final.yaml : le run final du combat (tout le jeu).

Banques : parties de la baseline (3 starters, badges 0-3) + fin de jeu forgée
(arènes 5-8, Conseil 4, Champion ; à PV pleins et « fatigués » ; équipes de 1 à 4 puis
de 6 Pokémon). Banc à quatre volets : début de partie, Ligue, Ligue fatiguée, Ligue à
6 Pokémon. La récompense vient de la variante retenue (`--reward`).

    PYTHONPATH=src python scripts/gen_final_config.py --reward v2-norm-bc --revealed
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml
from gen_compare_configs import TEST_SEEDS, TRAIN_SEEDS, VARIANTS

# Lots forgés : 100-139 (tous les dresseurs de fin de jeu), 150-189 (Ligue fatiguée),
# 200-239 et 250-289 (Ligue, équipes de 6 au niveau +3, à PV pleins puis fatiguées).
FORGED_TRAIN = (list(range(100, 140)) + list(range(150, 190)) + list(range(200, 240))
                + list(range(250, 290)))
LEAGUE_TEST = list(range(140, 148))
FATIGUE_TEST = list(range(190, 200))
TEAM6_TEST = list(range(240, 248)) + list(range(290, 298))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reward", default="v2-norm", choices=sorted(VARIANTS))
    p.add_argument("--total-timesteps", type=int, default=2_000_000)
    p.add_argument("--revealed", action="store_true", help="attaques adverses révélées")
    p.add_argument("--name", help="nom du run (défaut : battle-final-<récompense>[-rev])")
    args = p.parse_args()
    variant = VARIANTS[args.reward]
    cfg = yaml.safe_load(Path("configs/train/battle.yaml").read_text(encoding="utf-8"))
    name = args.name or f"battle-final-{args.reward}{'-rev' if args.revealed else ''}"
    cfg.update(name=name, total_timesteps=args.total_timesteps, checkpoint_every=100_000,
               n_envs=20, normalize_reward=variant["normalize_reward"])
    game = cfg["env"]
    game["bank"] = ["data/battles/baseline", "data/battles/forged"]
    game["seeds"] = TRAIN_SEEDS + FORGED_TRAIN
    game.pop("badges", None)
    game["milestone_weights"] = {"forged": 4.0}   # ~1 660 départs forgés sur ~8 600
    if args.revealed:
        game["revealed_moves"] = True
    if "reward" in variant:
        game["reward"] = copy.deepcopy(variant["reward"])
    if "bc" in variant:
        cfg["bc"] = copy.deepcopy(variant["bc"])
    forged = "data/battles/forged"
    cfg["bench"] = {
        "every": 250_000, "episodes": 300, "seeds": TEST_SEEDS, "workers": 4, "seed": 0,
        "suites": [
            {"name": "ligue", "bank": forged, "seeds": LEAGUE_TEST, "episodes": 120},
            {"name": "ligue_fatiguee", "bank": forged, "seeds": FATIGUE_TEST, "episodes": 100},
            {"name": "ligue6", "bank": forged, "seeds": TEAM6_TEST, "episodes": 100},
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
