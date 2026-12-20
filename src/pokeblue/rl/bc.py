"""Départ par imitation : le réseau apprend d'abord les décisions de la baseline.

Les décisions scriptées sont gratuites : on joue des combats de la banque
d'entraînement avec ScriptedBattlePolicy, on enregistre (observation, masque,
action), puis on entraîne la tête de politique de MaskablePPO par entropie croisée
avant le renforcement. Le modèle part du niveau de la baseline au lieu du hasard, ce
qui évite le creux du début d'entraînement (38 % de victoires contre les dresseurs à
25 000 décisions au palier « avant Pierre »).
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from pokeblue.rl.bank import BattleBank
from pokeblue.rl.battle_env import BattleEnv, BattleEnvConfig
from pokeblue.rl.bench import bench_entries
from pokeblue.skills.battle import ScriptedBattlePolicy


@dataclass
class BCConfig:
    episodes: int = 0              # 0 : pas d'imitation
    epochs: int = 20
    batch_size: int = 256
    learning_rate: float = 0.001
    workers: int = 6
    seed: int = 1


def _demo_chunk(args) -> tuple[list, list, list]:
    config, chunk = args
    env = BattleEnv(config, bank=BattleBank([e for e, _ in chunk]))
    policy = ScriptedBattlePolicy()
    obs, masks, actions = [], [], []
    try:
        for entry, flee in chunk:
            env.reset(options={"entry": entry, "flee_asked": flee})
            done = False
            while not done:
                mask, forced = env.policy.request
                action = policy.decide(env.state, mask, env.goal, forced)
                obs.append(env._obs())
                masks.append(np.asarray(mask, dtype=bool))
                actions.append(action)
                _, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
    finally:
        env.close()
    return obs, masks, actions


def collect_demos(config: BattleEnvConfig, bc: BCConfig):
    bank = BattleBank.load(config.bank, config.seeds, config.kinds, config.badges)
    entries = bench_entries(bank, bc.episodes, bc.seed, config.flee_prob)
    workers = max(1, min(bc.workers, len(entries)))
    chunks = [(config, entries[i::workers]) for i in range(workers)]
    ctx = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        parts = list(pool.map(_demo_chunk, chunks))
    obs = np.concatenate([np.asarray(p[0], dtype=np.float32) for p in parts if p[0]])
    masks = np.concatenate([np.asarray(p[1]) for p in parts if p[1]])
    actions = np.concatenate([np.asarray(p[2], dtype=np.int64) for p in parts if p[2]])
    return obs, masks, actions


def pretrain(model, obs: np.ndarray, masks: np.ndarray, actions: np.ndarray,
             bc: BCConfig) -> dict:
    """Entropie croisée sur la tête de politique ; renvoie perte et précision finales."""
    import torch as th

    policy = model.policy
    optimizer = th.optim.Adam(policy.parameters(), lr=bc.learning_rate)
    rng = np.random.default_rng(bc.seed)
    n = len(actions)
    device = policy.device
    loss_value = acc = 0.0
    for _ in range(bc.epochs):
        order = rng.permutation(n)
        for start in range(0, n, bc.batch_size):
            idx = order[start:start + bc.batch_size]
            o = th.as_tensor(obs[idx], device=device)
            a = th.as_tensor(actions[idx], device=device)
            dist = policy.get_distribution(o, action_masks=masks[idx])
            loss = -dist.log_prob(a).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with th.no_grad():
            dist = policy.get_distribution(th.as_tensor(obs, device=device), action_masks=masks)
            pred = dist.distribution.probs.argmax(dim=1).cpu().numpy()
            acc = float((pred == actions).mean())
            loss_value = float(-dist.log_prob(th.as_tensor(actions, device=device)).mean())
    return {"samples": n, "loss": loss_value, "accuracy": acc}
