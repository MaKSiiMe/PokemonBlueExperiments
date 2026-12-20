"""`pokeblue battle-bench` : compare des politiques de combat sur les mêmes départs.

    pokeblue battle-bench --policy scripted --policy runs/battle/<nom>/best.zip

Les départs viennent des parties de test (`bench.seeds` de la configuration
d'entraînement) : aucun n'a servi à l'entraînement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pokeblue.rl.bench import SCRIPTED, format_summary, run_bench
from pokeblue.rl.train import TrainConfig


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--policy", action="append", help="'scripted' ou chemin d'un modèle .zip "
                   "(répétable ; défaut : scripted)")
    p.add_argument("--config", type=Path, default=Path("configs/train/battle.yaml"))
    p.add_argument("--seeds", type=int, nargs="*", help="graines de partie (défaut : bench.seeds)")
    p.add_argument("--episodes", type=int, help="défaut : bench.episodes")
    p.add_argument("--workers", type=int, help="défaut : bench.workers")
    p.add_argument("--out", type=Path, help="écrit les résultats détaillés (JSON)")


def run(args: argparse.Namespace) -> int:
    config = TrainConfig.from_yaml(args.config)
    if args.seeds:
        config.bench.seeds = args.seeds
    env = config.test_env()
    results = {}
    for spec in args.policy or [SCRIPTED]:
        result = run_bench(env, spec, args.episodes or config.bench.episodes, config.bench.seed,
                           args.workers or config.bench.workers)
        results[spec] = result
        print(format_summary(spec, result["summary"]), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0
