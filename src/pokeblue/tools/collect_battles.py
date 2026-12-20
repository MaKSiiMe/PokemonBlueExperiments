"""`pokeblue collect-battles` : banque de départs de combats pour BattleEnv.

Joue N parties avec la baseline (configuration d'évaluation) et enregistre chaque
début de combat : `<out>/seed_XXX/*.state.gz` et `index.jsonl`, plus le rapport
d'évaluation habituel. Séparer ensuite entraînement et test par graine
(`configs/train/battle.yaml`).
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from pokeblue.eval.harness import EvalConfig, run_eval
from pokeblue.rl.bank import BattleBank


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=Path("configs/eval/baseline.yaml"))
    p.add_argument("--runs", type=int, default=8)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--workers", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--stop-at", help="arrête chaque partie dès ce jalon (ex. beat_misty)")
    p.add_argument("--starter", choices=("BULBASAUR", "CHARMANDER", "SQUIRTLE"),
                   help="Pokéball choisie au labo (défaut : celle de progression.yaml)")
    p.add_argument("--battle-policy", help="modèle de combat appris (sinon baseline scriptée)")
    p.add_argument("--out", type=Path, default=Path("data/battles/baseline"))


def run(args: argparse.Namespace) -> int:
    config = EvalConfig.from_yaml(args.config)
    config.runs, config.first_seed = args.runs, args.first_seed
    if args.workers is not None:
        config.workers = args.workers
    if args.max_steps is not None:
        config.run.max_steps = args.max_steps
    if args.stop_at:
        config.run.stop_at = args.stop_at
    if args.battle_policy:
        config.run.battle_policy = args.battle_policy
    if args.starter:
        config.run.strategy = dataclasses.replace(config.run.strategy, starter=args.starter)
    report = run_eval(config, args.out, battle_bank=True)
    summary = BattleBank.load(args.out).summary()
    print((args.out / "report.md").read_text(encoding="utf-8").split("## Jalons")[0])
    print(f"banque : {args.out} — {summary['entries']} combats {summary['kinds']}, "
          f"graines {summary['seeds']}, badges {summary['badges']} ({report['wall_time']} s)")
    return 0
