"""Runner : joue une partie avec l'orchestrateur et mesure ce qui se passe.

Un run part d'un savestate, attend un nombre de frames tiré de la graine (le
générateur aléatoire du jeu avance à chaque frame : rencontres et dégâts changent
d'un run à l'autre), puis enchaîne les actions jusqu'au Champion, au budget
d'actions ou à un blocage. Chaque échec de skill laisse un savestate dans
`<log_dir>/failures/`.

Options pour l'apprentissage (pokeblue.rl) :
- `battle_bank_dir` : chaque début de combat est sauvegardé (savestate gzip + une
  ligne de `index.jsonl`), ce qui alimente la banque de départs de BattleEnv ;
- `battle_policy` : chemin d'un modèle de combat appris, joué à la place de
  ScriptedBattlePolicy.
"""

from __future__ import annotations

import gzip
import json
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pokeblue.emulator.core import TICKS_PER_ACTION, Emulator
from pokeblue.knowledge.gen1_data import EVENTS, MAPS, SPECIES
from pokeblue.knowledge.navigation import Progress
from pokeblue.knowledge.progression import completed, milestones, next_milestone
from pokeblue.orchestrator.core import Orchestrator, SkillEvent
from pokeblue.orchestrator.strategy import Strategy, StrategyConfig
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import GameState, set_bits

BADGES = ("BOULDERBADGE", "CASCADEBADGE", "THUNDERBADGE", "RAINBOWBADGE",
          "SOULBADGE", "MARSHBADGE", "VOLCANOBADGE", "EARTHBADGE")
MILESTONE_CHECK_EVERY = 10
MAX_FAILURE_STATES = 40


@dataclass
class RunConfig:
    rom: str = "ROMs/PokemonBlue.gb"
    start_state: str = "states/PokemonBlue.gb.state"
    max_steps: int = 50_000
    seed: int = 0
    max_initial_wait: int = 600          # frames
    log_dir: str | None = None
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    progress_every: int = 0              # affiche l'avancement toutes les N actions (0 : jamais)
    stall_steps: int = 20_000            # arrêt si aucun jalon nouveau pendant N actions
    battle_bank_dir: str | None = None   # sauvegarde chaque début de combat (pokeblue.rl)
    battle_policy: str | None = None     # modèle de combat appris (sinon baseline scriptée)
    stop_at: str | None = None           # arrêt dès ce jalon atteint (palier d'évaluation)
    event_bank_dir: str | None = None    # sauvegarde à chaque drapeau d'événement levé


@dataclass
class RunResult:
    seed: int
    initial_wait: int
    steps: int = 0
    stop_reason: str = "budget"
    wall_time: float = 0.0
    milestones: dict[str, int] = field(default_factory=dict)   # jalon → action où il est atteint
    badges: dict[str, int] = field(default_factory=dict)
    next_milestone: str | None = None
    final_map: str = ""
    final_levels: list[int] = field(default_factory=list)
    kos: int = 0                    # Pokémon de l'équipe tombés K.O.
    blackouts: int = 0
    battles: dict[str, int] = field(default_factory=lambda: {"wild": 0, "trainer": 0})
    failures: list[dict] = field(default_factory=list)
    starter: str = ""
    final_party: list[str] = field(default_factory=list)
    events: dict[str, int] = field(default_factory=dict)       # drapeau du jeu → action où il se lève

    def to_json(self) -> dict:
        return asdict(self)


class MetricsTracker:
    def __init__(self, result: RunResult) -> None:
        self.result = result
        self.prev: GameState | None = None

    def update(self, state: GameState, step: int) -> None:
        prev, r = self.prev, self.result
        if prev is not None:
            if len(prev.party) == len(state.party):
                r.kos += sum(a.hp > 0 and b.hp == 0 and a.species == b.species
                             for a, b in zip(prev.party, state.party, strict=True))
            if state.all_fainted and not prev.all_fainted:
                r.blackouts += 1
            if state.battle is not None and prev.battle is None:
                r.battles["wild" if state.battle.is_wild else "trainer"] += 1
        if prev is None or state.event_flags != prev.event_flags:
            for e in set_bits(state.event_flags & ~(prev.event_flags if prev else 0)):
                if e in EVENTS:
                    r.events.setdefault(EVENTS[e], step)
        if step % MILESTONE_CHECK_EVERY == 0 or prev is None:
            for m in completed(Progress.from_state(state)):
                r.milestones.setdefault(m.id, step)
            for badge in BADGES:
                if state.has_badge(getattr(sym, f"BIT_{badge}")):
                    r.badges.setdefault(badge, step)
        self.prev = state


def battle_record(state: GameState, seed: int, step: int, path: str) -> dict:
    """Métadonnées d'un départ de combat (index de la banque)."""
    battle = state.battle
    m = next_milestone(state)
    return {
        "file": path, "seed": seed, "step": step,
        "map": MAPS[state.map_id].name,
        "kind": "wild" if battle.is_wild else "trainer" if battle.is_trainer else str(battle.kind),
        "battle_type": battle.battle_type,
        "enemy_party_count": battle.enemy_party_count,
        "party": [[SPECIES[mon.species].name if mon.species in SPECIES else mon.species, mon.level]
                  for mon in state.party],
        "badges": state.n_badges,
        "milestone": m.id if m else None,
    }


def run_episode(config: RunConfig) -> RunResult:
    rng = random.Random(config.seed)
    wait = rng.randrange(config.max_initial_wait + 1) if config.max_initial_wait else 0
    result = RunResult(seed=config.seed, initial_wait=wait, starter=config.strategy.starter)
    log_dir = Path(config.log_dir) if config.log_dir else None
    tracker = MetricsTracker(result)
    t0 = time.perf_counter()

    with Emulator(config.rom) as emu:
        emu.load_state(config.start_state)
        emu.tick(wait)

        def on_failure(event: SkillEvent) -> None:
            info = asdict(event)
            if log_dir and len(result.failures) < MAX_FAILURE_STATES:
                path = log_dir / "failures" / f"{event.step:06d}_{event.skill}.state"
                emu.save_state_to(path)
                info["savestate"] = str(path)
            result.failures.append(info)

        policy = None
        if config.battle_policy:
            from pokeblue.rl.policy import load_battle_policy  # torch : import paresseux
            policy = load_battle_policy(config.battle_policy)
        bank = Path(config.battle_bank_dir) if config.battle_bank_dir else None
        if bank:
            bank.mkdir(parents=True, exist_ok=True)
        events_dir = Path(config.event_bank_dir) / "events" if config.event_bank_dir else None
        if events_dir:
            events_dir.mkdir(parents=True, exist_ok=True)
        prev_flags = None
        last_milestone = milestones()[-1].id
        orch = Orchestrator(Strategy(config.strategy), on_failure=on_failure, seed=config.seed,
                            battle_policy=policy)
        state = GameState.from_memory(emu.snapshot())
        step = 0
        in_battle = False
        for step in range(config.max_steps):
            state = GameState.from_memory(emu.snapshot())
            tracker.update(state, step)
            if bank and state.battle is not None and not in_battle and state.party:
                name = f"{step:06d}.state.gz"
                (bank / name).write_bytes(gzip.compress(emu.save_state(), compresslevel=6))
                with open(bank / "index.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(battle_record(state, config.seed, step, name)) + "\n")
            in_battle = state.battle is not None
            if events_dir and prev_flags is not None and state.event_flags != prev_flags:
                new = [f for f in set_bits(state.event_flags & ~prev_flags) if f in EVENTS]
                if new:
                    name = f"{step:06d}.state.gz"
                    (events_dir / name).write_bytes(gzip.compress(emu.save_state(), compresslevel=6))
                    with open(events_dir / "index.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"file": name, "seed": config.seed, "step": step,
                                            "events": [EVENTS[e] for e in new],
                                            "map": MAPS[state.map_id].name,
                                            "badges": state.n_badges}) + "\n")
            prev_flags = state.event_flags
            button = orch.step(state)
            # Après le Champion, le générique ne rend plus la main à l'orchestrateur.
            if orch.finished or last_milestone in result.milestones:
                result.stop_reason = "champion"
                break
            if config.stop_at and config.stop_at in result.milestones:
                result.stop_reason = "milestone"
                break
            if orch.stuck:
                result.stop_reason = "stuck"
                break
            if step - max(result.milestones.values(), default=0) > config.stall_steps:
                result.stop_reason = "stalled"
                break
            if button:
                emu.act(button)
            else:
                emu.tick(TICKS_PER_ACTION)
            if config.progress_every and step % config.progress_every == 0:
                goal = orch.active_goal.kind if orch.active_goal else "-"
                print(f"[seed {config.seed}] {step:6d} {MAPS[state.map_id].name:<22} "
                      f"({state.x:2d},{state.y:2d}) niv {[m.level for m in state.party]} "
                      f"{goal:<9} jalons {len(result.milestones)}", flush=True)

        tracker.update(state, step)
        result.steps = step + 1
        result.wall_time = round(time.perf_counter() - t0, 1)
        m = next_milestone(state)
        result.next_milestone = m.id if m else None
        result.final_map = MAPS[state.map_id].name
        result.final_levels = [mon.level for mon in state.party]
        result.final_party = [SPECIES[mon.species].name for mon in state.party if mon.species in SPECIES]
        if log_dir:
            emu.save_state_to(log_dir / "final.state")
            (log_dir / "result.json").write_text(json.dumps(result.to_json(), indent=2), encoding="utf-8")
    return result
