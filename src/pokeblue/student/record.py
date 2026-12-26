"""Enregistrement des parties du professeur (orchestrateur et skills scriptés).

À chaque action : l'observation de l'élève (`obs.encode`) et le bouton que le
professeur veut presser (l'étiquette). Bruit DART : avec la probabilité `noise`, c'est
une action au hasard qui est exécutée, mais l'étiquette reste celle du professeur.
L'élève voit ainsi comment revenir sur le bon chemin après une erreur, au lieu d'une
seule trajectoire parfaite.

DAgger : avec `student` (modèle de l'élève), c'est l'élève qui joue avec la probabilité
1 − `beta`, le professeur sinon ; l'étiquette reste toujours le bouton du professeur. On
apprend ainsi ce qu'il faut faire dans les situations où l'élève se met lui-même, la
cause principale de la dérive d'un imitateur.

Le professeur est informé du bouton réellement joué (`Orchestrator.executed`), et ses
marches au hasard sont marquées non valides. Secours : quand l'élève tourne en rond
(`RESCUE_VISITS` passages sur une case en `RESCUE_WINDOW` actions), le professeur joue
`RESCUE_STEPS` actions, ce qui montre la sortie au lieu de répéter la même impasse.

Une partie s'arrête au jalon `stop_at` (réussite), au budget ou au blocage. Les
parties qui n'atteignent pas le jalon sont gardées, marquées comme échouées : on ne les
utilise pas pour l'imitation, pour ne pas copier les défauts du professeur.
"""

from __future__ import annotations

import json
import multiprocessing
import random
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from pokeblue.emulator.core import TICKS_PER_ACTION, Emulator
from pokeblue.knowledge.navigation import Progress
from pokeblue.knowledge.progression import completed
from pokeblue.orchestrator.core import Orchestrator
from pokeblue.orchestrator.strategy import Strategy, StrategyConfig
from pokeblue.state.game_state import GameState
from pokeblue.student.obs import (
    BUTTONS,
    N_ACTIONS,
    NOOP,
    SCREEN_SIZE,
    VEC_SIZE,
    action_of,
    encode,
)

MILESTONE_CHECK_EVERY = 10
RESCUE_WINDOW = 600
RESCUE_VISITS = 150
RESCUE_STEPS = 80


@dataclass
class RecordConfig:
    rom: str = "ROMs/PokemonBlue.gb"
    start_state: str = "states/PokemonBlue.gb.state"
    stop_at: str = "beat_brock"
    max_steps: int = 20_000
    max_initial_wait: int = 600
    noise: float = 0.1
    stall_steps: int = 20_000             # sans jalon nouveau (entraîner avant Pierre : ~7 000)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    student: str | None = None            # DAgger : modèle de l'élève (model.pt)
    beta: float = 0.5                     # DAgger : part des actions jouées par le professeur


def press(emu: Emulator, action: int) -> None:
    if action == NOOP:
        emu.tick(TICKS_PER_ACTION)
    else:
        emu.act(BUTTONS[action])


def record_episode(config: RecordConfig, seed: int, out_dir: Path) -> dict:
    done = out_dir / f"seed_{seed:03d}.json"               # écrit en dernier : partie complète
    settings = {k: v for k, v in asdict(config).items() if k != "strategy"}
    if done.exists():
        meta = json.loads(done.read_text(encoding="utf-8"))
        if meta.get("config") == settings:                 # reprise après une interruption
            return meta
    rng = random.Random(seed)
    wait = rng.randrange(config.max_initial_wait + 1) if config.max_initial_wait else 0
    # Pages allouées au fil de la partie : en listes float32, dix parties de 45 000 actions
    # dépassaient les 8 Go de la machine.
    tiles = np.zeros((config.max_steps, SCREEN_SIZE), np.uint8)
    vecs = np.zeros((config.max_steps, VEC_SIZE), np.float16)
    maps, labels, valid, actions = [], [], [], []
    recent: deque = deque(maxlen=RESCUE_WINDOW)
    rescue = rescues = 0
    milestones: dict[str, int] = {}
    t0 = time.perf_counter()
    with Emulator(config.rom) as emu:
        emu.load_state(config.start_state)
        emu.tick(wait)
        orch = Orchestrator(Strategy(config.strategy), seed=seed)
        student = None
        if config.student:
            from pokeblue.student.play import StudentPolicy
            student = StudentPolicy(config.student, temperature=1.0, seed=seed)
        prev = NOOP
        student_actions = 0
        step = 0
        for step in range(config.max_steps):
            state = GameState.from_memory(emu.snapshot())
            if step % MILESTONE_CHECK_EVERY == 0:
                for m in completed(Progress.from_state(state)):
                    milestones.setdefault(m.id, step)
                if config.stop_at in milestones:
                    break
                if step - max(milestones.values(), default=0) > config.stall_steps:
                    break
            label = action_of(orch.step(state))
            t, m, v = encode(state, prev, orch.cans)
            tiles[len(maps)], vecs[len(maps)] = t, v
            maps.append(m)
            labels.append(label)
            valid.append(not orch.wandering)
            free = state.battle is None and not state.scripted
            recent.append((state.map_id, state.x, state.y) if free else None)
            if student is not None and rescue == 0 and free and step % 20 == 0 \
                    and recent.count(recent[-1]) >= RESCUE_VISITS:
                rescue, rescues = RESCUE_STEPS, rescues + 1
                recent.clear()
            if rescue > 0:
                rescue -= 1
                executed = label
            elif student is not None and rng.random() >= config.beta:
                executed = student.act(state, prev, orch.cans)
                student_actions += 1
            elif rng.random() < config.noise:
                executed = rng.randrange(N_ACTIONS)
            else:
                executed = label
            orch.executed(None if executed == NOOP else BUTTONS[executed])
            press(emu, executed)
            actions.append(executed)
            prev = executed
    meta = {"seed": seed, "steps": step, "success": config.stop_at in milestones,
            "student_actions": student_actions, "rescues": rescues, "teacher_informed": True,
            "milestones": milestones, "wall_time": round(time.perf_counter() - t0, 1),
            "config": settings}
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"seed_{seed:03d}.npz", tiles=tiles[:len(maps)],
                        maps=np.asarray(maps, np.uint8), vecs=vecs[:len(maps)],
                        labels=np.asarray(labels, np.uint8), valid=np.asarray(valid, bool),
                        actions=np.asarray(actions, np.uint8))
    done.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _one(args) -> dict:
    config, seed, out_dir = args
    return record_episode(config, seed, Path(out_dir))


def record(config: RecordConfig, seeds: list[int], out_dir: str | Path, workers: int = 6) -> list[dict]:
    ctx = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=ctx) as pool:
        return list(pool.map(_one, [(config, s, str(out_dir)) for s in seeds]))
