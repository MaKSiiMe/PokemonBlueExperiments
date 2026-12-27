"""Point d'entrée unique : `pokeblue <commande>`.

    pokeblue build-knowledge  régénère les données issues de pokered (--check : vérifie)
    pokeblue make-states   régénère les savestates d'un manifeste (configs/states/*.yaml)
    pokeblue overlay       fenêtre de debug : écran + GameState + mode détecté
    pokeblue run           une partie jouée par l'orchestrateur (baseline scriptée)
    pokeblue eval          N parties, rapport (jalons, actions par badge, échecs par skill)
    pokeblue collect-battles  banque de départs de combats (parties de la baseline)
    pokeblue train         entraîne un skill (MaskablePPO), checkpoints et TensorBoard
    pokeblue forge-battles banque de combats de fin de jeu (arènes 5-8, Conseil 4, Champion)
    pokeblue battle-bench  compare politiques de combat scriptée et apprise
    pokeblue student-record  parties du professeur enregistrées pour l'élève (modèle unique)
    pokeblue visuals       vidéo et figures : professeur et élève comparés
    pokeblue dashboard     page de courbes : progression des modèles en jeu
    pokeblue track         envoie runs, évaluations et figures dans MLflow
    pokeblue student-train / student-eval  imitation de l'élève, parties jouées seul
    pokeblue league-bench  Conseil 4 enchaîné (PV, PP et objets conservés d'un combat à l'autre)
"""

from __future__ import annotations

import argparse
import sys

from pokeblue.tools import (
    battle_bench,
    build_knowledge,
    collect_battles,
    dashboard,
    evaluate,
    forge_battles,
    league_bench,
    make_states,
    overlay,
    play,
    student,
    student_record,
    student_reencode,
    track,
    train,
    visuals,
)

COMMANDS = {
    "build-knowledge": (build_knowledge, "régénère ou vérifie les données issues de pokered"),
    "make-states": (make_states, "régénère des savestates à partir d'un manifeste de recettes"),
    "overlay": (overlay, "affiche l'écran, le GameState et le mode détecté"),
    "run": (play, "joue une partie avec l'orchestrateur"),
    "eval": (evaluate, "évalue l'orchestrateur sur N parties"),
    "collect-battles": (collect_battles, "banque de départs de combats pour l'apprentissage"),
    "train": (train, "entraîne un skill appris (MaskablePPO)"),
    "forge-battles": (forge_battles, "banque de combats de fin de jeu (arènes 5-8, Ligue)"),
    "league-bench": (league_bench, "Conseil 4 enchaîné, PV/PP/objets conservés"),
    "student-record": (student_record, "parties du professeur enregistrées pour l'élève"),
    "student-train": (student.train, "imitation de l'élève (GPU)"),
    "student-eval": (student.evaluate, "l'élève joue seul de nouvelles parties"),
    "student-reencode": (student_reencode, "observation recalculée en rejouant les parties"),
    "track": (track, "envoie les runs et les évaluations dans MLflow"),
    "visuals": (visuals, "vidéo et figures : professeur et élève comparés"),
    "dashboard": (dashboard, "page de courbes : progression des modèles en jeu"),
    "battle-bench": (battle_bench, "compare des politiques de combat sur des départs de test"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pokeblue", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (module, help_text) in COMMANDS.items():
        module.add_arguments(sub.add_parser(name, help=help_text))
    args = parser.parse_args(argv)
    return COMMANDS[args.command][0].run(args)


if __name__ == "__main__":
    sys.exit(main())
