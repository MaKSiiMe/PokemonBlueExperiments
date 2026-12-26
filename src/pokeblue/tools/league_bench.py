"""`pokeblue league-bench` : Conseil 4 enchaîné (PV, PP et objets conservés).

    pokeblue league-bench --policy scripted --policy runs/battle/<nom>/best.zip
    pokeblue league-bench --policy scripted --seeds 200-279 --save-bank data/battles/league

Graines de test conseillées : 300-339 (équipes jamais vues). `--save-bank` range les
départs de fin de Ligue (équipe entamée) pour l'entraînement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pokeblue.rl.league import LeagueConfig, run_league, summarize
from pokeblue.tools.forge_battles import parse_seeds


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--policy", action="append", help="'scripted' ou modèle .zip (répétable)")
    p.add_argument("--seeds", default="300-339")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--team-level", type=int, default=60)
    p.add_argument("--team-size", type=int, help="Pokémon par équipe (défaut : 1 à 4 au hasard)")
    p.add_argument("--bag", default="HYPER_POTION:5,SUPER_POTION:5",
                   help="sac de départ, ex. FULL_RESTORE:3,HYPER_POTION:5 ('' : vide)")
    p.add_argument("--save-bank", help="dossier où ranger les départs de fin de Ligue")
    p.add_argument("--out", type=Path, help="résultats détaillés (JSON)")


def run(args: argparse.Namespace) -> int:
    bag = {k: int(v) for k, v in (x.split(":") for x in args.bag.split(",") if x)}
    config = LeagueConfig(team_level=args.team_level, team_size=args.team_size, bag=bag,
                          bank_dir=args.save_bank)
    report = {}
    for spec in args.policy or ["scripted"]:
        results = run_league(config, spec, parse_seeds(args.seeds), args.workers)
        s = summarize(results)
        report[spec] = {"summary": s, "runs": results}
        beaten = "  ".join(f"{k} {v:.0%}" for k, v in s["beaten"].items())
        print(f"{spec}\n  {s['runs']} Ligues — battu : {beaten}  — Champion : {s['champion']:.0%}"
              f" — objets utilisés : {s['items_used']:.1f}", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0
