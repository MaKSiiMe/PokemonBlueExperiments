"""`pokeblue student-train` et `pokeblue student-eval` : imitation et parties de l'élève.

    pokeblue student-train --data data/student/brock --out runs/student/brock-bc
    pokeblue student-eval --model runs/student/brock-bc/model.pt --seeds 500-515
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from pokeblue.tools.forge_battles import parse_seeds


def add_train_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", action="append", help="dossier(s) d'enregistrements")
    p.add_argument("--train-seeds", default="0-31")
    p.add_argument("--val-seeds", default="32-39")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--init", help="modèle de départ (DAgger)")
    p.add_argument("--old-obs", action="store_true",
                   help="témoin : sans les informations ajoutées le 26/12 (PNJ, objets ramassés…)")
    p.add_argument("--out", default="runs/student/brock-bc")


def run_train(args: argparse.Namespace) -> int:
    from pokeblue.student.train import StudentTrainConfig, train

    config = StudentTrainConfig(data=args.data or ["data/student/brock"],
                                train_seeds=parse_seeds(args.train_seeds),
                                val_seeds=parse_seeds(args.val_seeds), epochs=args.epochs,
                                out=args.out, init=args.init, old_obs=args.old_obs)
    print(f"modèle : {train(config)}")
    return 0


def add_eval_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True)
    p.add_argument("--seeds", default="500-515", help="parties jamais vues")
    p.add_argument("--stop-at", default="beat_brock")
    p.add_argument("--max-steps", type=int, default=30_000)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--stall-steps", type=int, default=10_000,
                   help="arrêt après N actions sans jalon nouveau")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path)


def run_eval(args: argparse.Namespace) -> int:
    from pokeblue.student.play import PlayConfig, play

    config = PlayConfig(stop_at=args.stop_at, max_steps=args.max_steps,
                        temperature=args.temperature, stall_steps=args.stall_steps)
    results = play(config, args.model, parse_seeds(args.seeds), args.workers)
    ok = [r for r in results if r["success"]]
    reached: dict[str, int] = {}
    for r in results:
        for m in r["milestones"]:
            reached[m] = reached.get(m, 0) + 1
    steps = [r["milestones"][args.stop_at] for r in ok]
    print(f"{len(ok)}/{len(results)} parties atteignent {args.stop_at}"
          + (f" (médiane {int(statistics.median(steps))} actions)" if steps else ""))
    print("jalons atteints : " + ", ".join(f"{m} {n}/{len(results)}" for m, n in reached.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


class _Train:
    add_arguments = staticmethod(add_train_arguments)
    run = staticmethod(run_train)


class _Eval:
    add_arguments = staticmethod(add_eval_arguments)
    run = staticmethod(run_eval)


train = _Train
evaluate = _Eval
