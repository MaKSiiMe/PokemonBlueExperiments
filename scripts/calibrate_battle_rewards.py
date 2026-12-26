"""Calibre la récompense « une seule monnaie » de BattleEnv sur la banque de départs.

Tout coût est ramené à des actions de jeu perdues, puis divisé par `UNIT` (les actions
qui valent une unité de récompense, soit la valeur d'une victoire) :
- argent : ¥ gagnés par action, mesurés entre départs successifs d'une même partie
  (médiane des pentes) ; une Potion (300 ¥, data/items/prices.asm) coûte donc 300/m actions ;
- Centre Pokémon : longueur du plus court chemin (Navigator) du lieu du combat au
  Centre le plus proche, aller et retour ; un blackout coûte un aller simple (on
  réapparaît au Centre et il faut revenir) plus la moitié de l'argent (règle de la
  Gen 1) ; finir le combat avec une fraction f de PV perdus avance le prochain soin,
  estimé à f × un aller-retour.

    PYTHONPATH=src python scripts/calibrate_battle_rewards.py data/battles/baseline
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from pokeblue.emulator.core import Emulator
from pokeblue.knowledge.navigation import Navigator, Square
from pokeblue.skills.field import nurse_maps
from pokeblue.state.game_state import GameState

POTION_PRICE = 300
SAMPLE = 120


def main(root: Path) -> None:
    entries = [json.loads(line) | {"dir": index.parent}
               for index in sorted(root.glob("seed_*/index.jsonl"))
               for line in index.read_text(encoding="utf-8").splitlines()]
    by_seed = defaultdict(list)
    for e in entries:
        by_seed[e["seed"]].append(e)

    slopes, trips, money_at_battle = [], [], []
    centers = set(nurse_maps())
    with Emulator("ROMs/PokemonBlue.gb") as emu:
        def read(e) -> GameState:
            emu.load_state(gzip.decompress((e["dir"] / e["file"]).read_bytes()))
            return GameState.from_memory(emu.snapshot())

        for _seed, items in sorted(by_seed.items()):
            items.sort(key=lambda e: e["step"])
            first, last = read(items[0]), read(items[-1])
            span = items[-1]["step"] - items[0]["step"]
            if span > 0:
                slopes.append((last.money - first.money) / span)
        step = max(1, len(entries) // SAMPLE)
        for e in entries[::step]:
            state = read(e)
            money_at_battle.append(state.money)
            nav = Navigator.from_state(state)
            path = nav.search([Square(e["map"], state.x, state.y)], lambda sq: sq.map in centers)
            if path is not None:
                trips.append(2 * (len(path.squares) - 1))

    m = statistics.median(slopes)
    trip = statistics.median(trips)
    money = statistics.median(money_at_battle)
    potion_actions = POTION_PRICE / m
    blackout_actions = trip / 2 + (money / 2) / m
    unit = trip                                     # 1 unité = un aller-retour au Centre
    print(f"argent : {m:.3f} ¥/action (médiane sur {len(slopes)} parties)")
    print(f"aller-retour au Centre : {trip:.0f} actions (médiane sur {len(trips)} combats)")
    print(f"argent au début d'un combat : {money:.0f} ¥ (médiane)")
    print(f"Potion : {potion_actions:.0f} actions ; blackout : {blackout_actions:.0f} actions")
    print("\npoids proposés (1 unité = un aller-retour au Centre) :")
    print(f"  item_used: {-potion_actions / unit:.2f}")
    print(f"  loss: {-blackout_actions / unit:.2f}")
    print("  hp_lost_end: -1.0     # fraction des PV de l'équipe perdue à la fin du combat")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/battles/baseline"))
