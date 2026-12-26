"""`pokeblue student-record` : parties du professeur enregistrées pour l'élève.

    pokeblue student-record --seeds 0-39 --stop-at beat_brock --out data/student/brock
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from pokeblue.student.record import RecordConfig, record
from pokeblue.tools.forge_battles import parse_seeds


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seeds", default="0-39")
    p.add_argument("--stop-at", default="beat_brock", help="jalon de fin de partie")
    p.add_argument("--max-steps", type=int, default=20_000)
    p.add_argument("--noise", type=float, default=0.1, help="part d'actions au hasard (DART)")
    p.add_argument("--starter", choices=("BULBASAUR", "CHARMANDER", "SQUIRTLE"))
    p.add_argument("--student", help="DAgger : modèle de l'élève qui joue une partie des actions")
    p.add_argument("--beta", type=float, default=0.5, help="DAgger : part jouée par le professeur")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("data/student/brock"))


def run(args: argparse.Namespace) -> int:
    config = RecordConfig(stop_at=args.stop_at, max_steps=args.max_steps, noise=args.noise,
                          student=args.student, beta=args.beta)
    if args.starter:
        config.strategy = dataclasses.replace(config.strategy, starter=args.starter)
    metas = record(config, parse_seeds(args.seeds), args.out, args.workers)
    ok = [m for m in metas if m["success"]]
    steps = sorted(m["milestones"][args.stop_at] for m in ok)
    print(f"{len(ok)}/{len(metas)} parties atteignent {args.stop_at} ; "
          f"actions médiane {steps[len(steps) // 2] if steps else '-'} ; "
          f"{sum(m['steps'] for m in metas)} exemples → {args.out}")
    return 0
