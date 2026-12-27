"""L'élève joue seul : nouvelle partie, aucun script, un bouton par action.

Mesure : jalons atteints (et à quelle action), comparés au professeur sur les mêmes
graines. Le choix du bouton se fait par tirage selon les probabilités du réseau
(`temperature` 1) ou par le bouton le plus probable (`temperature` 0).
"""

from __future__ import annotations

import multiprocessing
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from pokeblue.emulator.core import Emulator
from pokeblue.knowledge.navigation import Progress
from pokeblue.knowledge.progression import completed
from pokeblue.skills.puzzles import TrashCanMemory
from pokeblue.state.game_state import GameState
from pokeblue.student.obs import (
    CORE_SIZE,
    FULL_SIZE,
    MEMORY_SIZE,
    NOOP,
    V2_SIZE,
    VEC_SIZE,
    encode,
)
from pokeblue.student.record import MILESTONE_CHECK_EVERY, press


@dataclass
class PlayConfig:
    rom: str = "ROMs/PokemonBlue.gb"
    start_state: str = "states/PokemonBlue.gb.state"
    stop_at: str = "beat_brock"
    max_steps: int = 30_000
    max_initial_wait: int = 600
    temperature: float = 1.0
    stall_steps: int = 10_000


class StudentPolicy:
    def __init__(self, model_path: str, temperature: float = 1.0, seed: int = 0) -> None:
        import torch as th

        from pokeblue.student.model import StudentNet, vec_size_of

        th.set_num_threads(1)
        self.th = th
        weights = th.load(model_path, map_location="cpu")
        self.model = StudentNet(vec_size=vec_size_of(weights))
        self.model.load_state_dict(weights)
        if self.model.vec_size not in (CORE_SIZE, V2_SIZE, FULL_SIZE, MEMORY_SIZE, VEC_SIZE):
            raise ValueError(f"{model_path} : observation de {self.model.vec_size} valeurs, "
                             f"attendu {VEC_SIZE} (ou {MEMORY_SIZE}, {FULL_SIZE}, {V2_SIZE}, {CORE_SIZE} avant)")
        self.model.eval()
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.memory = TrashCanMemory()

    def act(self, state: GameState, prev: int, memory: TrashCanMemory | None = None) -> int:
        """`memory` : celle de la partie, si l'élève ne joue pas à chaque pas (DAgger)."""
        th = self.th
        t, m, v = encode(state, prev, memory or self.memory)
        with th.no_grad():
            logits, _ = self.model(th.as_tensor(t[None]), th.as_tensor([m]), th.as_tensor(v[None]))
        logits = logits[0].numpy().astype(np.float64)
        if self.temperature <= 0:
            return int(logits.argmax())
        p = np.exp((logits - logits.max()) / self.temperature)
        return int(self.rng.choice(len(p), p=p / p.sum()))


def play_episode(config: PlayConfig, model_path: str, seed: int) -> dict:
    rng = random.Random(seed)
    wait = rng.randrange(config.max_initial_wait + 1) if config.max_initial_wait else 0
    policy = StudentPolicy(model_path, config.temperature, seed)
    milestones: dict[str, int] = {}
    t0 = time.perf_counter()
    with Emulator(config.rom) as emu:
        emu.load_state(config.start_state)
        emu.tick(wait)
        prev, step = NOOP, 0
        for step in range(config.max_steps):
            state = GameState.from_memory(emu.snapshot())
            if step % MILESTONE_CHECK_EVERY == 0:
                for m in completed(Progress.from_state(state)):
                    milestones.setdefault(m.id, step)
                if config.stop_at in milestones:
                    break
                if step - max(milestones.values(), default=0) > config.stall_steps:
                    break
            action = policy.act(state, prev)
            press(emu, action)
            prev = action
        last = GameState.from_memory(emu.snapshot())
    return {"seed": seed, "steps": step, "success": config.stop_at in milestones,
            "milestones": milestones, "levels": [m.level for m in last.party],
            "wall_time": round(time.perf_counter() - t0, 1)}


def _one(args) -> dict:
    config, model_path, seed = args
    return play_episode(config, model_path, seed)


def play(config: PlayConfig, model_path: str, seeds: list[int], workers: int = 6) -> list[dict]:
    ctx = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(max_workers=max(1, workers), mp_context=ctx) as pool:
        return list(pool.map(_one, [(config, model_path, s) for s in seeds]))
