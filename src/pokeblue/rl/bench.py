"""Banc de combat : plusieurs politiques sur la même liste de départs.

La liste est tirée une fois (graine fixe) dans les parties de test : chaque politique
joue exactement les mêmes combats, avec le même objectif de fuite, ce qui donne une
comparaison appariée. La baseline scriptée est la référence que tout modèle appris
doit battre (décision du 01/10).
"""

from __future__ import annotations

import multiprocessing
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from pokeblue.rl.bank import BankEntry, BattleBank
from pokeblue.rl.battle_env import BattleEnv, BattleEnvConfig
from pokeblue.skills.battle import BattlePolicy, ScriptedBattlePolicy

SCRIPTED = "scripted"


def make_policy(spec: str) -> BattlePolicy:
    if spec == SCRIPTED:
        return ScriptedBattlePolicy()
    from pokeblue.rl.policy import load_battle_policy

    return load_battle_policy(spec)


def bench_entries(bank: BattleBank, episodes: int, seed: int,
                  flee_prob: float) -> list[tuple[BankEntry, bool]]:
    rng = random.Random(seed)
    entries = list(bank.entries)
    rng.shuffle(entries)
    if episodes < len(entries):
        entries = entries[:episodes]
    return [(e, e.kind == "wild" and rng.random() < flee_prob) for e in entries]


def play(env: BattleEnv, policy: BattlePolicy, entry: BankEntry, flee_asked: bool) -> dict:
    """Un combat joué par `policy` ; renvoie issue, récompense et statistiques."""
    env.reset(options={"entry": entry, "flee_asked": flee_asked})
    total, done, info = 0.0, False, {}
    while not done:
        mask, forced = env.policy.request
        action = policy.decide(env.state, mask, env.goal, forced)
        _, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
    return {"file": str(entry.path), "kind": entry.kind, "flee_asked": flee_asked,
            "outcome": info.get("outcome", "truncated"), "reward": total,
            "decisions": info["decisions"], "party_hp": info.get("party_hp", 0.0),
            "items_used": info.get("items_used", 0)}


def _play_chunk(args) -> list[dict]:
    config, spec, chunk = args
    policy = make_policy(spec)
    bank = BattleBank([e for e, _ in chunk])
    env = BattleEnv(config, bank=bank)
    try:
        return [play(env, policy, e, flee) for e, flee in chunk]
    finally:
        env.close()


def summarize(episodes: list[dict]) -> dict:
    def rates(items: list[dict]) -> dict:
        n = len(items) or 1
        out = {o: sum(e["outcome"] == o for e in items) / n
               for o in ("win", "loss", "escape", "truncated")}
        out["episodes"] = len(items)
        out["reward"] = statistics.fmean(e["reward"] for e in items) if items else 0.0
        out["decisions"] = statistics.fmean(e["decisions"] for e in items) if items else 0.0
        out["party_hp"] = statistics.fmean(e["party_hp"] for e in items) if items else 0.0
        out["items_used"] = sum(e.get("items_used", 0) for e in items)
        return out

    return {"all": rates(episodes),
            "wild": rates([e for e in episodes if e["kind"] == "wild"]),
            "trainer": rates([e for e in episodes if e["kind"] == "trainer"])}


def run_bench(config: BattleEnvConfig, spec: str, episodes: int = 200, seed: int = 0,
              workers: int = 1) -> dict:
    """Joue `episodes` départs de `config.seeds` avec la politique `spec`
    ("scripted" ou chemin d'un modèle)."""
    bank = BattleBank.load(config.bank, config.seeds, config.kinds, config.badges)
    entries = bench_entries(bank, episodes, seed, config.flee_prob)
    workers = max(1, min(workers, len(entries)))
    chunks = [entries[i::workers] for i in range(workers)]
    config = replace(config)
    if workers == 1:
        played = _play_chunk((config, spec, chunks[0]))
    else:
        # forkserver : on peut être appelé depuis l'entraînement (torch chargé, threads).
        ctx = multiprocessing.get_context("forkserver")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            played = [ep for part in pool.map(_play_chunk, [(config, spec, c) for c in chunks])
                      for ep in part]
    return {"policy": spec, "summary": summarize(played), "episodes": played}


def format_summary(name: str, summary: dict) -> str:
    rows = []
    for kind in ("all", "wild", "trainer"):
        s = summary[kind]
        if s["episodes"]:
            rows.append(f"  {kind:<8} n={s['episodes']:<4} victoires {s['win']:.0%}  défaites "
                        f"{s['loss']:.0%}  fuites {s['escape']:.0%}  tronqués {s['truncated']:.0%}  "
                        f"récompense {s['reward']:+.2f}  décisions {s['decisions']:.1f}  "
                        f"PV restants {s['party_hp']:.0%}  objets {s['items_used']}")
    return f"{name}\n" + "\n".join(rows)
