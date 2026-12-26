"""`pokeblue student-reencode` : observation recalculée sur les parties déjà enregistrées.

    pokeblue student-reencode data/student/misty data/student/misty-dag4 --out data/student/v2

L'émulateur est déterministe : même départ, même attente (tirée de la graine), mêmes
boutons donnent la même partie. On rejoue donc les boutons enregistrés pour refaire
`tiles` et `vecs` avec l'encodeur actuel, sans professeur ni élève. Chaque pas est vérifié (carte,
position et écran identiques à l'enregistrement) ; une partie qui diverge est refusée.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def recorded_actions(data: dict[str, np.ndarray]) -> np.ndarray:
    """Boutons joués : enregistrés tels quels, sinon relus dans « action précédente »."""
    from pokeblue.rl.features import OBS_SIZE
    from pokeblue.student.obs import CORE_SIZE, N_ACTIONS, NOOP

    if "actions" in data:
        return data["actions"]
    start = CORE_SIZE - OBS_SIZE - N_ACTIONS
    previous = data["vecs"][:, start:start + N_ACTIONS].argmax(1)
    return np.append(previous[1:], NOOP).astype(np.uint8)       # le dernier n'a pas de suite


def reencode(args: tuple[Path, Path]) -> tuple[str, int]:
    source, target = args
    from pokeblue.emulator.core import Emulator
    from pokeblue.state.game_state import GameState
    from pokeblue.student.obs import NOOP, SCREEN_SIZE, TILES, VEC_SIZE, encode
    from pokeblue.student.record import press

    if target.exists():
        return source.name, 0
    meta = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    data = dict(np.load(source))
    actions = recorded_actions(data)
    vecs = np.zeros((len(actions), VEC_SIZE), np.float16)
    screens = np.zeros((len(actions), SCREEN_SIZE), np.uint8)
    wait = meta["config"]["max_initial_wait"]
    with Emulator(meta["config"]["rom"]) as emu:
        emu.load_state(meta["config"]["start_state"])
        emu.tick(random.Random(meta["seed"]).randrange(wait + 1) if wait else 0)
        prev = NOOP
        for i, action in enumerate(actions):
            screens[i], map_id, vecs[i] = encode(GameState.from_memory(emu.snapshot()), prev)
            if map_id != data["maps"][i] or not np.array_equal(screens[i, :TILES],
                                                                          data["tiles"][i, :TILES]):
                raise ValueError(f"{source} : le rejeu diverge à l'action {i}")
            press(emu, int(action))
            prev = int(action)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".tmp.npz")
    np.savez_compressed(partial, **(data | {"tiles": screens, "vecs": vecs, "actions": actions}))
    shutil.copy(source.with_suffix(".json"), target.with_suffix(".json"))
    partial.rename(target)
    return source.name, len(actions)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("folders", type=Path, nargs="+", help="dossiers d'enregistrements")
    p.add_argument("--out", type=Path, required=True, help="dossier parent des copies")
    p.add_argument("--limit", type=int, help="parties par dossier (essai)")
    p.add_argument("--workers", type=int, default=10)


def run(args: argparse.Namespace) -> int:
    jobs = [(npz, args.out / folder.name / npz.name) for folder in args.folders
            for npz in sorted(folder.glob("seed_*.npz"))[:args.limit]]
    ctx = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
        done = list(pool.map(reencode, jobs))
    print(f"{sum(n > 0 for _, n in done)}/{len(jobs)} parties recalculées, "
          f"{sum(n for _, n in done)} exemples, aucune divergence → {args.out}")
    return 0
