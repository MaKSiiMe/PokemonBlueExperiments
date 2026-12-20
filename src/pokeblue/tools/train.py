"""`pokeblue train battle` : entraîne la politique de combat (MaskablePPO).

    pokeblue train battle --config configs/train/battle.yaml
    pokeblue train battle --config … --resume runs/battle/<nom>/latest.zip
    tensorboard --logdir runs/battle

Voir pokeblue.rl.train pour le contenu du dossier de run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

SKILLS = ("battle",)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("skill", choices=SKILLS)
    p.add_argument("--config", type=Path, default=Path("configs/train/battle.yaml"))
    p.add_argument("--name", help="remplace `name` (dossier du run)")
    p.add_argument("--total-timesteps", type=int, help="remplace `total_timesteps` (décisions)")
    p.add_argument("--n-envs", type=int, help="remplace `n_envs` (instances PyBoy)")
    p.add_argument("--resume", help="reprend depuis un modèle .zip (compteur conservé) ; "
                   "'auto' : le plus récent du dossier du run s'il y en a un")


def latest_model(run_dir: Path) -> str | None:
    """Modèle le plus récent d'un run (checkpoints, latest.zip, interrupted.zip)."""
    candidates = [*run_dir.glob("checkpoints/*.zip"), *run_dir.glob("latest.zip"),
                  *run_dir.glob("interrupted.zip")]
    return str(max(candidates, key=lambda p: p.stat().st_mtime)) if candidates else None


def run(args: argparse.Namespace) -> int:
    from pokeblue.rl.train import TrainConfig, train

    config = TrainConfig.from_yaml(args.config)
    if args.name:
        config.name = args.name
    if args.total_timesteps:
        config.total_timesteps = args.total_timesteps
    if args.n_envs:
        config.n_envs = args.n_envs
    resume = args.resume
    if resume == "auto":
        resume = latest_model(config.run_dir)
        print(f"reprise : {resume}" if resume else "nouveau run", flush=True)
    run_dir = train(config, resume=resume)
    print(f"run : {run_dir}")
    return 0
