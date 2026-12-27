"""Génère knowledge/trainer_sight.yaml : où chaque dresseur attaque quand on passe devant lui.

    python scripts/gen_trainer_sight.py [--check]

Sources (pret/pokered) : macros `trainer EVENT, portée` des scripts/*.asm, position et
direction dans data/maps/objects. Le jeu ne regarde que l'alignement et la distance
(TrainerEngage, engine/overworld/trainer_sight.asm) : un mur ne cache rien.
"""

from __future__ import annotations

import sys

from _codegen import ROOT, base_parser, write_or_check
from gen_mandatory_events import trainer_objects, trainer_zones

from pokeblue.knowledge.maps import load_map

OUT = ROOT / "src/pokeblue/knowledge/trainer_sight.yaml"
HEADER = """# Généré par scripts/gen_trainer_sight.py. Ne pas modifier à la main.
# Événement levé quand le dresseur est battu : carte, n° d'objet, puis cases où il attaque.
"""


def main() -> int:
    args = base_parser(__doc__, OUT).parse_args()
    lines, trainers = [HEADER], trainer_objects()
    for event, (name, squares) in sorted(trainer_zones().items()):
        inside = sorted(sq for sq in squares if load_map(name).in_bounds(*sq))
        if inside:
            lines.append(f"{event}: {{map: {name}, object: {trainers[event][1].index}, squares: {[list(sq) for sq in inside]}}}\n")
    return write_or_check(args.out, "".join(lines), args.check)


if __name__ == "__main__":
    sys.exit(main())
