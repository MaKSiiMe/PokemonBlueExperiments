"""Conseil 4 enchaîné : Olga → Aldo → Agatha → Peter → Champion, sans soin entre deux.

Au vrai Conseil 4, l'équipe garde ses PV, ses PP et ses statuts d'une salle à la
suivante, et le sac se vide au fil des soins. Une suite de combats isolés à PV pleins
(forge_battles) surestime donc l'agent. Ici, une équipe forgée (pokeblue.rl.forge)
affronte les cinq dresseurs d'affilée : après chaque victoire, le combat suivant est
armé avec l'équipe telle qu'elle est (`arm_battle`, sans réécrire l'équipe).

Limite connue : entre deux salles, le jeu permettrait de se soigner depuis le menu ;
aucun skill ne le fait encore, on ne soigne qu'en combat.

Mesure : jusqu'où chaque politique va (salles franchies, Ligue complète). Option :
`bank_dir` range le début de chaque combat après le premier (équipe déjà entamée)
comme départ ordinaire, pour entraîner le modèle sur des situations de fin de Ligue.
"""

from __future__ import annotations

import gzip
import json
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from pokeblue.emulator.core import TICKS_PER_ACTION, Emulator
from pokeblue.knowledge.gen1_data import ITEM_IDS, SPECIES, TRAINER_PARTIES
from pokeblue.rl.forge import arm_battle, bag_bytes, write_bytes, write_party
from pokeblue.skills.base import Goal
from pokeblue.skills.battle import HEALING_ITEMS, BattleSkill
from pokeblue.skills.dialog import dialog_button
from pokeblue.state.game_state import GameState
from pokeblue.state.mode_detector import Mode, detect_mode

ELITE_FOUR = (("LORELEI", 1), ("BRUNO", 1), ("AGATHA", 1), ("LANCE", 1))
BATTLE_BUDGET = 8000            # actions par combat
GOAL = Goal("battle", {"heal_below": 0.25, "flee_below": 0.0, "flee_wild": False})


@dataclass
class LeagueConfig:
    rom: str = "ROMs/PokemonBlue.gb"
    source: str = "data/battles/baseline"     # sauvegardes d'overworld (events/)
    team_level: int = 60                      # niveau de référence de l'équipe forgée
    team_size: int | None = None              # None : 1 à 4 Pokémon tirés au hasard
    bag: dict[str, int] = field(default_factory=lambda: {"HYPER_POTION": 5, "SUPER_POTION": 5})
    bank_dir: str | None = None               # départs de fin de Ligue (équipe entamée)


def _read(emu: Emulator) -> GameState:
    return GameState.from_memory(emu.snapshot())


def _to_overworld(emu: Emulator, limit: int = 400) -> GameState | None:
    """Fait défiler textes et scènes jusqu'à l'overworld libre."""
    for _ in range(limit):
        s = _read(emu)
        if s.battle is None and detect_mode(s) is Mode.OVERWORLD and not s.scripted:
            return s
        button = dialog_button(s) if s.battle is None else "a"
        emu.act(button) if button else emu.tick(TICKS_PER_ACTION)
    return None


def _healing_items(s: GameState) -> int:
    return sum(s.item_count(ITEM_IDS[i]) for i in HEALING_ITEMS)


def play_battle(emu: Emulator, policy) -> tuple[str, int]:
    """Attend le début du combat armé, le joue avec `policy` ; renvoie (issue, actions)."""
    for _ in range(300):
        s = _read(emu)
        if s.battle is not None:
            break
        emu.tick(TICKS_PER_ACTION)
    else:
        return "no_battle", 0
    skill = BattleSkill(policy)
    skill.start(GOAL, s)
    actions = 0
    while s.battle is not None and not s.all_fainted and actions < BATTLE_BUDGET:
        button = skill.act(s)
        emu.act(button) if button else emu.tick(TICKS_PER_ACTION)
        actions += 1
        s = _read(emu)
    if s.all_fainted:
        return "loss", actions
    return ("win" if s.battle is None else "truncated"), actions


def run_gauntlet(config: LeagueConfig, policy, seed: int, starts: list[bytes]) -> dict:
    from pokeblue.tools.forge_battles import random_team

    rng = random.Random(seed)
    rival_party = rng.randint(1, 3)
    gauntlet = [*ELITE_FOUR, ("RIVAL3", rival_party)]
    with Emulator(config.rom) as emu:
        emu.load_state(rng.choice(starts))
        if _to_overworld(emu) is None:
            return {"seed": seed, "error": "départ sans overworld"}
        team = random_team(rng, config.team_level, config.team_size)
        write_party(emu, team, seed=rng.randrange(1 << 30))
        write_bytes(emu, bag_bytes(config.bag))
        start = _read(emu)
        result = {"seed": seed, "team": [[SPECIES[m.species].name, m.level] for m in start.party],
                  "rival_party": rival_party, "stages": [], "cleared": 0}
        items_before = _healing_items(start)
        for k, (trainer, party) in enumerate(gauntlet):
            arm_battle(emu, trainer, party)
            if config.bank_dir and k > 0:
                _save_start(emu, config.bank_dir, seed, trainer, party)
            outcome, actions = play_battle(emu, policy)
            s = _read(emu)
            result["stages"].append({"trainer": trainer, "outcome": outcome, "actions": actions,
                                     "party_hp": round(s.party_hp / max(s.party_max_hp, 1), 3)})
            if outcome != "win" or _to_overworld(emu) is None:
                break
            result["cleared"] = k + 1
        result["items_used"] = items_before - _healing_items(_read(emu))
        result["champion"] = result["cleared"] == len(gauntlet)
    return result


def _save_start(emu: Emulator, bank_dir: str, seed: int, trainer: str, party: int) -> None:
    """Départ de banque : combat armé, équipe entamée (le combat démarre au chargement)."""
    s = _read(emu)
    folder = Path(bank_dir) / f"seed_{seed:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{trainer.lower()}{party}.state.gz"
    (folder / name).write_bytes(gzip.compress(emu.save_state(), compresslevel=6))
    record = {"file": name, "seed": seed, "step": 0, "map": trainer, "kind": "trainer",
              "battle_type": 0, "enemy_party_count": len(TRAINER_PARTIES[trainer][party - 1]),
              "party": [[SPECIES[m.species].name, m.level, m.hp] for m in s.party],
              "badges": 8, "milestone": f"league:{trainer}:{party}"}
    with open(folder / "index.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _chunk(args) -> list[dict]:
    from pokeblue.rl.bench import make_policy

    config, spec, seeds = args
    from pokeblue.tools.forge_battles import overworld_states

    starts = overworld_states(Path(config.source))
    policy = make_policy(spec)
    return [run_gauntlet(config, policy, seed, starts) for seed in seeds]


def run_league(config: LeagueConfig, spec: str, seeds: list[int], workers: int = 4) -> list[dict]:
    workers = max(1, min(workers, len(seeds)))
    chunks = [(config, spec, seeds[i::workers]) for i in range(workers)]
    ctx = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        return sorted((r for part in pool.map(_chunk, chunks) for r in part),
                      key=lambda r: r["seed"])


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if "error" not in r]
    n = len(ok) or 1
    names = ["LORELEI", "BRUNO", "AGATHA", "LANCE", "RIVAL3"]
    return {"runs": len(ok),
            "reached": {name: sum(r["cleared"] >= i for r in ok) / n for i, name in enumerate(names)},
            "beaten": {name: sum(r["cleared"] > i for r in ok) / n for i, name in enumerate(names)},
            "champion": sum(r["champion"] for r in ok) / n,
            "items_used": sum(r["items_used"] for r in ok) / n}
