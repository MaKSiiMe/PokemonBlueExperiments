"""`pokeblue dashboard` : la progression des modèles en jeu, en une page à ouvrir.

    pokeblue dashboard            # figures/tableau.html

Relit les évaluations (`logs/eval/student/`) : courbes d'avancée selon les actions
jouées, taux par version et par étape, suivi des 507 événements du jeu (obligatoires en
évidence, `knowledge.events`), vidéo et trajets de `pokeblue visuals` s'ils
existent. Aucun serveur, aucune partie rejouée ; relancer la commande met la page à jour.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from pokeblue.knowledge.events import AREAS, game_events, goals
from pokeblue.tools.track import seed_evaluations
from pokeblue.tools.visuals import LABELS

TEMPLATE = Path(__file__).with_name("dashboard.html")
IDS = list(LABELS)
GOALS = ("beat_brock", "beat_misty", "beat_lt_surge")      # fins d'évaluation utilisées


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


def teacher_events(reports: list[Path]) -> dict | None:
    return event_rates([r for f in reports if f.exists()
                        for r in json.loads(f.read_text(encoding="utf-8"))["results"]])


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


def teacher(folder: Path) -> dict | None:
    games = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("seed_*.json"))]
    return {"name": "professeur", "goal": goal_of(games), "games": slim(games)} if games else None


def media(figures: Path, names: list[str]) -> list[dict]:
    """Vidéo et trajets du modèle le plus récent qui en a."""
    for name in reversed(names):
        found = {key: f"{name}/{file}" for key, file in (("video", "video.mp4"), ("routes", "trajets.png"))
                 if (figures / name / file).exists()}
        if found:
            return [{"name": name, **found}]
    return []


def render(root: Path, reference: str, teacher_data: Path, out: Path,
           teacher_reports: list[Path] | None = None) -> str:
    found = models(root)
    if not found:
        raise SystemExit("aucune évaluation dans logs/eval/student")
    data = {"milestones": [{"id": k, "label": v} for k, v in LABELS.items()], "models": found,
            "teacher": teacher(teacher_data), "reference": reference,
            "events": game_events(), "areas": [name for name, _ in AREAS], "goals": len(goals()),
            "teacherEvents": teacher_events(teacher_reports or []),
            "media": media(out.parent, [m["name"] for m in found]), "date": time.strftime("%d/%m/%Y à %H:%M")}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return re.sub(r"/\*DATA\*/null", lambda _: blob, TEMPLATE.read_text(encoding="utf-8"), count=1)


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--reference", default="surge-dag3", help="modèle comparé à l'ouverture")
    p.add_argument("--teacher-data", type=Path, default=Path("data/student/surge"),
                   help="parties du professeur (courbe en pointillés)")
    p.add_argument("--teacher-reports", type=Path, nargs="*",
                   default=[Path("logs/eval/speed-2/report.json")],
                   help="`pokeblue eval` complets : événements levés par le professeur")
    p.add_argument("--out", type=Path, default=Path("figures/tableau.html"))


def run(args: argparse.Namespace) -> int:
    page = render(Path("."), args.reference, args.teacher_data, args.out, args.teacher_reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"page : {args.out.resolve()}")
    return 0
