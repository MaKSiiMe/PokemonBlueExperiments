"""`pokeblue forge-battles` : banque de combats de fin de jeu (arènes 5-8, Conseil 4,
Champion), absente des parties de la baseline qui s'arrêtent au 4ᵉ badge.

Chaque départ : une sauvegarde de l'overworld (prise dans les `events/` d'une banque
existante), une équipe tirée d'un ensemble plausible au niveau du dresseur (± écart),
puis le combat forgé (pokeblue.rl.forge) ; la sauvegarde est prise au début du combat
et rangée comme un départ ordinaire (`seed_XXX/index.jsonl`), donc BattleEnv et
battle-bench l'utilisent sans changement. Graine = numéro de lot : entraînement et
test se séparent par graine, comme pour la banque de la baseline.

    pokeblue forge-battles --seeds 100-147 --out data/battles/forged

Les lots forgés sont numérotés à partir de 100, pour ne pas se confondre avec les
graines des parties de la baseline quand on entraîne sur les deux banques à la fois.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path

from pokeblue.emulator.core import TICKS_PER_ACTION, Emulator
from pokeblue.knowledge.gen1_data import SPECIES, TRAINER_PARTIES
from pokeblue.rl.forge import ForgedMon, arm_battle, bag_bytes, write_bytes, write_party
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import GameState
from pokeblue.state.mode_detector import Mode, detect_mode

# Dresseurs qui comptent pour la fin du jeu : (classe, n° d'équipe, badges avant le combat)
BOSSES = [("KOGA", 1, 4), ("SABRINA", 1, 5), ("BLAINE", 1, 6), ("GIOVANNI", 3, 7),
          ("LORELEI", 1, 8), ("BRUNO", 1, 8), ("AGATHA", 1, 8), ("LANCE", 1, 8),
          ("RIVAL3", 1, 8), ("RIVAL3", 2, 8), ("RIVAL3", 3, 8)]
LEAGUE = [("LORELEI", 1, 8), ("BRUNO", 1, 8), ("AGATHA", 1, 8), ("LANCE", 1, 8),
          ("RIVAL3", 1, 8), ("RIVAL3", 2, 8), ("RIVAL3", 3, 8)]
# Équipes plausibles : lignée du starter, Lokhlass (Sylphe SARL), Pokémon faciles à
# obtenir en chemin. La première espèce mène l'équipe.
LEADS = ["VENUSAUR", "CHARIZARD", "BLASTOISE"]
EXTRAS = ["LAPRAS", "SNORLAX", "PIDGEOT", "RAICHU", "JOLTEON", "VAPOREON", "FLAREON",
          "DUGTRIO", "ARCANINE", "GYARADOS", "KADABRA", "NIDOKING", "NIDOQUEEN"]


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def random_team(rng: random.Random, boss_level: int, size: int | None = None,
                level_bonus: int = 0) -> list[ForgedMon]:
    size = size or rng.choice((1, 2, 2, 3, 3, 4))
    species = [rng.choice(LEADS)] + rng.sample(EXTRAS, size - 1)
    team = []
    for i, name in enumerate(species):
        level = boss_level + level_bonus + rng.randint(-6, 4) - (3 if i else 0)
        level = max(5, min(100, level))
        team.append(ForgedMon(name, level, stat_exp=rng.randint(0, 25_000)))
    return team


def apply_fatigue(emu: Emulator, rng: random.Random) -> None:
    """Équipe entamée comme au fil du Conseil 4 : PV entre 30 et 100 %, PP partiellement
    dépensés, parfois un Pokémon (autre que le premier) K.O. ; sac de soins variable."""
    from pokeblue.knowledge.gen1_data import MOVES

    s = GameState.from_memory(emu.snapshot())
    for i, mon in enumerate(s.party):
        base = sym.W_PARTY_MON1 + i * sym.PARTYMON_STRUCT_LENGTH
        hp = 0 if i and rng.random() < 0.1 else max(1, round(mon.max_hp * rng.uniform(0.3, 1.0)))
        write_bytes(emu, {base + sym.MON_HP: hp.to_bytes(2, "big")})
        pp = bytes(rng.randint(MOVES[m].pp // 3, MOVES[m].pp) if m else 0 for m in mon.moves)
        write_bytes(emu, {base + sym.MON_PP: pp})
    bag = {"HYPER_POTION": rng.randint(0, 5), "SUPER_POTION": rng.randint(0, 5),
           "FULL_RESTORE": rng.choice((0, 0, 1, 2))}
    write_bytes(emu, bag_bytes(bag))


def overworld_states(bank: Path, limit: int = 40) -> list[bytes]:
    states = []
    for index in sorted(bank.glob("seed_*/events/index.jsonl")):
        lines = index.read_text(encoding="utf-8").splitlines()
        for line in lines[-3:]:
            states.append(gzip.decompress((index.parent / json.loads(line)["file"]).read_bytes()))
        if len(states) >= limit:
            break
    if not states:
        raise SystemExit(f"aucune sauvegarde d'événement dans {bank} : lancer collect-battles")
    return states


def forge_seed(emu: Emulator, seed: int, starts: list[bytes], per_boss: int, out: Path,
               bosses: list = BOSSES, fatigue: bool = False, team_size: int | None = None,
               level_bonus: int = 0) -> int:
    rng = random.Random(seed)
    folder = out / f"seed_{seed:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for trainer, party, badges in bosses:
        boss_level = max(lv for _, lv in TRAINER_PARTIES[trainer][party - 1])
        for k in range(per_boss):
            emu.load_state(rng.choice(starts))
            for _ in range(60):
                emu.tick(TICKS_PER_ACTION)
                s = GameState.from_memory(emu.snapshot())
                if detect_mode(s) is Mode.OVERWORLD and not s.scripted and s.battle is None:
                    break
            team = random_team(rng, boss_level, team_size, level_bonus)
            write_party(emu, team, seed=rng.randrange(1 << 30))
            if fatigue:
                apply_fatigue(emu, rng)
            arm_battle(emu, trainer, party)
            for _ in range(200):
                emu.tick(TICKS_PER_ACTION)
                s = GameState.from_memory(emu.snapshot())
                if s.battle is not None:
                    break
            if s.battle is None:
                continue
            name = f"{trainer.lower()}{party}_{k:02d}{'f' if fatigue else ''}.state.gz"
            (folder / name).write_bytes(gzip.compress(emu.save_state(), compresslevel=6))
            record = {"file": name, "seed": seed, "step": count, "map": trainer, "kind": "trainer",
                      "battle_type": 0, "enemy_party_count": len(TRAINER_PARTIES[trainer][party - 1]),
                      "party": [[SPECIES[m.species].name, m.level] for m in s.party],
                      "badges": badges,
                      "milestone": f"forged{'-fatigue' if fatigue else ''}:{trainer}:{party}"}
            with open(folder / "index.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            count += 1
    return count


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seeds", default="100-147", help="lots, ex. 100-139,140-147")
    p.add_argument("--per-boss", type=int, default=2, help="combats par dresseur et par lot")
    p.add_argument("--source", type=Path, default=Path("data/battles/baseline"),
                   help="banque dont on prend les sauvegardes d'overworld (events/)")
    p.add_argument("--rom", default="ROMs/PokemonBlue.gb")
    p.add_argument("--league-only", action="store_true", help="Conseil 4 et Champion seulement")
    p.add_argument("--team-size", type=int, help="Pokémon par équipe (défaut : 1 à 4)")
    p.add_argument("--level-bonus", type=int, default=0, help="niveaux ajoutés à l'équipe")
    p.add_argument("--fatigue", action="store_true",
                   help="équipe entamée (PV, PP, K.O., sac variable) comme en cours de Ligue")
    p.add_argument("--out", type=Path, default=Path("data/battles/forged"))


def run(args: argparse.Namespace) -> int:
    starts = overworld_states(args.source)
    total = 0
    with Emulator(args.rom) as emu:
        for seed in parse_seeds(args.seeds):
            total += forge_seed(emu, seed, starts, args.per_boss, args.out,
                                LEAGUE if args.league_only else BOSSES, args.fatigue,
                                args.team_size, args.level_bonus)
    print(f"{total} combats forgés → {args.out} ({args.per_boss} par dresseur et par lot)")
    return 0
