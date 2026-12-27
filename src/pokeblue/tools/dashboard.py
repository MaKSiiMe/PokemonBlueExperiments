"""`pokeblue dashboard` : la progression des modèles en jeu, en une page à ouvrir.

    pokeblue dashboard            # figures/tableau.html

Relit les évaluations du professeur (`logs/eval/*/report.json`) et de l'élève
(`logs/eval/student/`) : parcours jusqu'au Champion, temps passé entre deux badges, parties
une à une, progression des versions, suivi des 507 événements du jeu (obligatoires en
évidence, `knowledge.events`), schémas Archify (`docs/diagrams/tableau/`), vidéo et trajets
de `pokeblue visuals` s'ils existent. Aucun serveur, aucune partie rejouée ; relancer la commande met la page à jour.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import statistics
import time
from pathlib import Path

from pokeblue.knowledge.events import AREAS, game_events, goals
from pokeblue.tools.track import seed_evaluations
from pokeblue.tools.visuals import LABELS

TEMPLATE = Path(__file__).with_name("dashboard.html")
DOCS = Path(__file__).parents[3] / "docs/diagrams"
IDS = list(LABELS)
GOALS = ("beat_brock", "beat_misty", "beat_lt_surge")      # fins d'évaluation utilisées
STATIONS = {"beat_brock": ("Pierre", "Argenta"), "beat_misty": ("Ondine", "Azuria"),
            "beat_lt_surge": ("Major Bob", "Carmin"), "beat_erika": ("Érika", "Céladopole"),
            "beat_koga": ("Koga", "Parmanie"), "beat_sabrina": ("Morgane", "Safrania"),
            "beat_blaine": ("Auguste", "Cramois'Île"), "beat_viridian_giovanni": ("Giovanni", "Jadielle"),
            "beat_lance": ("Conseil des 4", "Plateau Indigo"), "beat_champion": ("Champion", "Plateau Indigo")}
STARTERS = {"BULBASAUR": "Bulbizarre", "CHARMANDER": "Salamèche", "SQUIRTLE": "Carapuce"}
# Noms des versions de docs/diagrams/teacher_history.json, écrits en anglais pour le README.
VERSIONS = {"Full route, first try": "Route entière, 1er essai", "On foot": "À pied",
            "Bike, Fly, Repel": "Vélo, Vol, Repousses", "Speedrun tips": "Astuces de speedrun",
            "Trainers, PP": "Dresseurs et PP"}
# Schéma → (section de la page, titre).
DIAGRAMS = {"route": ("route", "La route, étape par étape"),
            "professeur": ("teacher", "Comment le professeur choisit un bouton"),
            "eleve": ("student", "Comment l'élève apprend")}


def goal_of(games: list[dict]) -> str:
    """Étape où s'arrêtait l'évaluation : la dernière d'une partie réussie, sinon le
    premier badge au-delà de l'étape la plus lointaine."""
    furthest = max((IDS.index(m) for g in games for m in g["milestones"] if m in IDS), default=0)
    if any(g.get("success") for g in games):
        return IDS[furthest]
    return next((g for g in GOALS if IDS.index(g) >= furthest), IDS[-1])


def slim(games: list[dict]) -> list[dict]:
    return [{"seed": g["seed"], "steps": g["steps"],
             "milestones": {m: s for m, s in g["milestones"].items() if m in LABELS}} for g in games]


def event_rates(games: list[dict]) -> dict | None:
    """Part des parties où chaque événement s'est levé, et action médiane. Les évaluations
    d'avant le 27/12 n'enregistraient pas les événements : None."""
    games = [g for g in games if g.get("events")]
    if not games:
        return None
    steps: dict[str, list[int]] = {}
    for g in games:
        for event, step in g["events"].items():
            steps.setdefault(event, []).append(step)
    done = [sum(any(e in g["events"] for e in goal) for goal in goals()) for g in games]
    return {"games": len(games), "goals": int(statistics.median(done)), "best": max(done),
            "rates": {e: [len(s), int(statistics.median(s))] for e, s in steps.items()}}


def teacher_games(reports: list[Path]) -> list[dict]:
    return [r for f in reports if f.exists() for r in json.loads(f.read_text(encoding="utf-8"))["results"]]


def teacher_run(games: list[dict]) -> dict | None:
    """Parties complètes du professeur : ce que la page montre de chacune, et les événements."""
    if not games:
        return None
    return {"games": [{"seed": g["seed"], "steps": g["steps"], "won": "beat_champion" in g["milestones"],
                       "starter": STARTERS.get(g["starter"], g["starter"]), "blackouts": g["blackouts"],
                       "failures": len(g["failures"]), "wild": g["battles"]["wild"], "trainer": g["battles"]["trainer"],
                       "level": max(g["final_levels"], default=0),
                       "at": {m: s for m, s in g["milestones"].items() if m in STATIONS}} for g in games],
            "events": event_rates(games)}


def versions(history: Path) -> list[dict]:
    """Versions du professeur qui ont battu le Champion au moins une fois."""
    if not history.exists():
        return []
    return [{"name": VERSIONS.get(v["name"], v["name"]), "steps": v["median"]["beat_champion"],
             "won": v["reached"]["beat_champion"], "runs": v["runs"]}
            for v in json.loads(history.read_text(encoding="utf-8")) if "beat_champion" in v["median"]]


def diagrams(folder: Path) -> list[dict]:
    """Schémas Archify, inclus dans la page : elle reste lisible seule."""
    return [{"section": section, "title": title,
             "src": "data:image/svg+xml;base64," + base64.b64encode((folder / f"{name}.svg").read_bytes()).decode()}
            for name, (section, title) in DIAGRAMS.items() if (folder / f"{name}.svg").exists()]


def models(root: Path) -> list[dict]:
    """Une entrée par modèle évalué, toutes graines réunies, dans l'ordre chronologique."""
    evals, out = root / "logs/eval/student", []
    for metrics in (root / "runs/student").glob("*/metrics.json"):
        name = metrics.parent.name
        files = [evals / f"{name}.json", evals / f"{name}-fresh.json", *seed_evaluations(evals, name).values()]
        files = [f for f in files if f.exists()]
        games = {g["seed"]: g for f in files for g in json.loads(f.read_text(encoding="utf-8"))}
        if games:
            found = list(games.values())
            out.append({"name": name, "goal": goal_of(found), "games": slim(found),
                        "events": event_rates(found), "time": min(f.stat().st_mtime for f in files)})
    return sorted(out, key=lambda m: m["time"])


def teacher(games: list[dict]) -> dict | None:
    """Courbe du professeur sur les étapes de l'élève : chaque partie s'arrête à la dernière."""
    found = slim(games)
    for g in found:
        g["steps"] = g["milestones"].get(IDS[-1], g["steps"])
    return {"name": "professeur", "goal": IDS[-1], "games": found} if found else None


def media(figures: Path, names: list[str]) -> list[dict]:
    """Vidéo et trajets du modèle le plus récent qui en a."""
    for name in reversed(names):
        found = {key: f"{name}/{file}" for key, file in (("video", "video.mp4"), ("routes", "trajets.png"))
                 if (figures / name / file).exists()}
        if found:
            return [{"name": name, **found}]
    return []


def render(root: Path, reference: str, out: Path, teacher_reports: list[Path],
           previous_reports: list[Path]) -> str:
    found = models(root)
    if not found:
        raise SystemExit("aucune évaluation dans logs/eval/student")
    games = teacher_games(teacher_reports)
    data = {"milestones": [{"id": k, "label": v} for k, v in LABELS.items()], "models": found,
            "teacher": teacher(games), "reference": reference,
            "events": game_events(), "areas": [name for name, _ in AREAS], "goals": len(goals()),
            "run": teacher_run(games), "before": teacher_run(teacher_games(previous_reports)),
            "stations": [{"id": k, "name": n, "place": p} for k, (n, p) in STATIONS.items()],
            "versions": versions(DOCS / "teacher_history.json"), "diagrams": diagrams(DOCS / "tableau"),
            "media": media(out.parent, [m["name"] for m in found]), "date": time.strftime("%d/%m/%Y à %H:%M")}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return re.sub(r"/\*DATA\*/null", lambda _: blob, TEMPLATE.read_text(encoding="utf-8"), count=1)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--reference", default="surge-dag3", help="modèle comparé à l'ouverture")
    p.add_argument("--teacher-reports", type=Path, nargs="*",
                   default=[Path("logs/eval/seek-final/report.json")],
                   help="`pokeblue eval` complets du professeur actuel")
    p.add_argument("--previous-reports", type=Path, nargs="*",
                   default=[Path("logs/eval/speed-2/report.json")],
                   help="ceux de la version à laquelle le comparer")
    p.add_argument("--out", type=Path, default=Path("figures/tableau.html"))


def run(args: argparse.Namespace) -> int:
    page = render(Path("."), args.reference, args.out, args.teacher_reports, args.previous_reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"page : {args.out.resolve()}")
    return 0
