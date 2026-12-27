"""`pokeblue track` : envoie les runs et les évaluations dans MLflow.

    MLFLOW_TRACKING_URI=http://<serveur>:<port> pokeblue track
    pokeblue track --only misty-dag4 --artifact figures/progression.png

L'outil relit ce que les entraînements écrivent déjà (`runs/`, `logs/eval/`,
`data/student/`) : l'historique est importé, et un entraînement ne dépend jamais du
serveur. Il parle à l'API REST de MLflow avec la bibliothèque standard, donc sans
dépendance de plus. Relançable à volonté : un run dont les fichiers n'ont pas changé est
laissé tel quel, un run modifié est remplacé.

Deux expériences :
- `pokeblue-eleve`  : un run par modèle d'élève (scores, événements obligatoires, `model.pt`),
  et un par professeur (référence) ;
- `pokeblue-combat` : politiques de combat (PPO) et référence scriptée.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

MILESTONES = ("get_starter", "rival_oaks_lab", "get_oaks_parcel", "get_pokedex", "beat_brock",
              "cross_mt_moon", "beat_cerulean_rival", "beat_misty", "get_ss_ticket",
              "get_hm01_cut", "beat_lt_surge", "beat_erika")
BATCH = 900                              # limite de l'API : 1 000 métriques par appel


@dataclass
class Record:
    """Un run à publier, construit à partir de fichiers locaux."""

    experiment: str
    name: str
    params: dict[str, str] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    metrics: list[tuple[str, float, int]] = field(default_factory=list)   # (clé, valeur, pas)
    artifacts: list[Path] = field(default_factory=list)
    start: float = 0.0

    def digest(self) -> str:
        h = hashlib.sha256(json.dumps([self.params, self.tags, self.metrics], sort_keys=True,
                                      default=str).encode())
        for path in self.artifacts:
            h.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
        return h.hexdigest()[:16]


class Mlflow:
    def __init__(self, uri: str) -> None:
        self.uri = uri.rstrip("/")

    def call(self, method: str, path: str, body: dict | None = None, **query) -> dict:
        url = f"{self.uri}/api/2.0/{path}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(url, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.loads(response.read() or b"{}")

    def experiment(self, name: str) -> str:
        try:
            found = self.call("GET", "mlflow/experiments/get-by-name", experiment_name=name)
            return found["experiment"]["experiment_id"]
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
        return self.call("POST", "mlflow/experiments/create", {"name": name})["experiment_id"]

    def published(self, experiment_id: str) -> dict[str, tuple[str, str]]:
        """nom → (identifiant, empreinte) des runs déjà publiés par cet outil."""
        out, token = {}, None
        while True:
            body = {"experiment_ids": [experiment_id], "max_results": 500}
            if token:
                body["page_token"] = token
            page = self.call("POST", "mlflow/runs/search", body)
            for run in page.get("runs", []):
                tags = {t["key"]: t["value"] for t in run["data"].get("tags", [])}
                if "pokeblue.digest" in tags:
                    out[tags["mlflow.runName"]] = (run["info"]["run_id"], tags["pokeblue.digest"])
            token = page.get("next_page_token")
            if not token:
                return out

    def publish(self, experiment_id: str, record: Record) -> str:
        start = int((record.start or time.time()) * 1000)
        tags = record.tags | {"pokeblue.digest": record.digest()}
        run = self.call("POST", "mlflow/runs/create", {
            "experiment_id": experiment_id, "run_name": record.name, "start_time": start,
            "tags": [{"key": k, "value": str(v)[:5000]} for k, v in tags.items()]})
        run_id = run["run"]["info"]["run_id"]
        self.call("POST", "mlflow/runs/log-batch", {"run_id": run_id, "params": [
            {"key": k, "value": str(v)[:5000]} for k, v in list(record.params.items())[:100]]})
        for i in range(0, len(record.metrics), BATCH):
            self.call("POST", "mlflow/runs/log-batch", {"run_id": run_id, "metrics": [
                {"key": k, "value": float(v), "timestamp": start, "step": step}
                for k, v, step in record.metrics[i:i + BATCH]]})
        for path in record.artifacts:
            target = f"{experiment_id}/{run_id}/artifacts/{urllib.parse.quote(path.name)}"
            request = urllib.request.Request(
                f"{self.uri}/api/2.0/mlflow-artifacts/artifacts/{target}",
                data=path.read_bytes(), method="PUT",
                headers={"Content-Type": "application/octet-stream"})
            urllib.request.urlopen(request, timeout=120).close()
        self.call("POST", "mlflow/runs/update",
                  {"run_id": run_id, "status": "FINISHED", "end_time": start})
        return run_id


# ── Lecture des fichiers locaux ───────────────────────────────────────────────

def game_metrics(results: list[dict], prefix: str) -> list[tuple[str, float, int]]:
    """Taux et actions (médiane) par jalon, sur une liste de parties."""
    out = [(f"{prefix}/parties", len(results), 0)]
    for k, name in enumerate(MILESTONES):
        steps = [r["milestones"][name] for r in results if name in r["milestones"]]
        if not steps:
            continue
        rate = len(steps) / len(results)
        out.append((f"{prefix}/{name}", rate, 0))
        out.append((f"{prefix}_actions/{name}", statistics.median(steps), 0))
        out.append((f"{prefix}/progression", rate, k))     # courbe : abscisse = n° du jalon
    return out


def event_metrics(results: list[dict], prefix: str) -> list[tuple[str, float, int]]:
    """Accomplissements obligatoires pour finir le jeu : médiane et meilleure partie."""
    from pokeblue.tools.dashboard import event_rates  # dashboard importe ce module
    rates = event_rates(results)
    return [] if rates is None else [(f"{prefix}/evenements_obligatoires", rates["goals"], 0),
                                     (f"{prefix}/evenements_obligatoires_max", rates["best"], 0)]


def seed_evaluations(folder: Path, name: str) -> dict[str, Path]:
    """« première-dernière graine » → évaluation du modèle `name` sur ces graines."""
    found = {p.stem.removeprefix(f"{name}-"): p for p in sorted(folder.glob(f"{name}-*.json"))}
    return {seeds: p for seeds, p in found.items() if re.fullmatch(r"\d+-\d+", seeds)}


def student_records(root: Path) -> list[Record]:
    records = []
    for metrics_file in sorted((root / "runs/student").glob("*/metrics.json")):
        name = metrics_file.parent.name
        if name == "debug":
            continue
        raw = json.loads(metrics_file.read_text(encoding="utf-8"))
        config = raw["config"]
        record = Record("pokeblue-eleve", name, start=metrics_file.stat().st_mtime,
                        params={k: v for k, v in config.items() if not isinstance(v, list)},
                        tags={"type": "élève", "données": ", ".join(
                                  Path(d).name for d in config["data"]),
                              "mémoire": str(config.get("memory", False))},
                        artifacts=[f for f in (metrics_file, metrics_file.with_name("model.pt"))
                                   if f.exists()])
        record.params["parties_entrainement"] = len(config["train_seeds"])
        for h in raw["history"]:
            for part, label in (("train", "entrainement"), ("val", "validation")):
                record.metrics.append((f"{label}/precision", h[part]["accuracy"], h["epoch"]))
                record.metrics.append((f"{label}/perte", h[part]["loss"], h["epoch"]))
        for suffix, prefix in (("", "seul"), ("-t1", "seul"), ("-long", "seul_long"),
                               ("-fresh", "vierge"), ("-b", "seul_b")):
            path = root / f"logs/eval/student/{name}{suffix}.json"
            if path.exists():
                record.metrics += game_metrics(json.loads(path.read_text(encoding="utf-8")), prefix)
                record.artifacts.append(path)
        # `<modèle>-<première>-<dernière graine>.json` : mêmes graines, donc comparables.
        for seeds, path in seed_evaluations(root / "logs/eval/student", name).items():
            games = json.loads(path.read_text(encoding="utf-8"))
            record.metrics += game_metrics(games, f"graines_{seeds}") + event_metrics(games, f"graines_{seeds}")
            record.artifacts.append(path)
        records.append(record)
    for folder in ("brock2", "misty", "surge", "v6/erika"):
        metas = [json.loads(f.read_text(encoding="utf-8"))
                 for f in sorted((root / "data/student" / folder).glob("seed_*.json"))]
        if metas:
            records.append(Record("pokeblue-eleve", f"professeur-{Path(folder).name}",
                                  start=(root / "data/student" / folder).stat().st_mtime,
                                  params={"bruit": metas[0]["config"]["noise"],
                                          "jalon_final": metas[0]["config"]["stop_at"]},
                                  tags={"type": "professeur"},
                                  metrics=game_metrics(metas, "seul")))
    return records


def battle_records(root: Path) -> list[Record]:
    records = []
    for bench in sorted((root / "runs").glob("*/*/bench.jsonl")):
        folder = bench.parent
        if "smoke" in folder.name:               # essais techniques
            continue
        record = Record("pokeblue-combat", folder.name, start=bench.stat().st_mtime,
                        tags={"type": "PPO", "série": folder.parent.name},
                        artifacts=[f for f in (folder / "config.yaml", folder / "bc.json")
                                   if f.exists()])
        for line in bench.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            for suite, summary in (row.get("suites") or {"principal": row["summary"]}).items():
                for kind in ("all", "trainer"):
                    for key in ("win", "loss", "reward", "party_hp", "items_used"):
                        if key in summary.get(kind, {}):
                            record.metrics.append((f"{suite}/{kind}_{key}", summary[kind][key],
                                                   row["timesteps"]))
        reference = folder / "baseline_bench.json"
        if reference.exists():
            raw = json.loads(reference.read_text(encoding="utf-8"))
            for suite, summary in ({"principal": raw} if "all" in raw else raw).items():
                record.metrics.append((f"{suite}/script_win", summary["all"]["win"], 0))
        records.append(record)
    for path in sorted((root / "logs/eval/night").glob("*.json")):
        for spec, result in json.loads(path.read_text(encoding="utf-8")).items():
            summary = result["summary"]
            record = Record("pokeblue-combat", f"ligue-{path.stem}", start=path.stat().st_mtime,
                            tags={"type": "Ligue enchaînée", "politique": spec})
            record.metrics = [(f"ligue/{k.lower()}", v, 0) for k, v in summary["beaten"].items()]
            record.metrics += [("ligue/parties", summary["runs"], 0),
                               ("ligue/objets", summary["items_used"], 0)]
            records.append(record)
    return records


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--uri", default=os.environ.get("MLFLOW_TRACKING_URI"),
                   help="serveur MLflow (défaut : MLFLOW_TRACKING_URI)")
    p.add_argument("--only", action="append", help="ne publier que ces runs (répétable)")
    p.add_argument("--artifact", action="append", type=Path, default=[],
                   help="fichier joint au(x) run(s) de --only (vidéo, figure)")
    p.add_argument("--dry-run", action="store_true", help="liste sans rien envoyer")


def run(args: argparse.Namespace) -> int:
    if args.artifact and not args.only:
        raise SystemExit("--artifact demande --only (le run auquel joindre les fichiers)")
    root = Path(".")
    records = [r for r in student_records(root) + battle_records(root)
               if not args.only or r.name in args.only]
    if args.dry_run:
        for r in records:
            print(f"{r.experiment:16} {r.name:28} {len(r.params):3d} paramètres "
                  f"{len(r.metrics):4d} métriques {len(r.artifacts)} fichiers")
        return 0
    if not args.uri:
        raise SystemExit("serveur inconnu : définir MLFLOW_TRACKING_URI ou --uri")
    client = Mlflow(args.uri)
    sent = 0
    for name in sorted({r.experiment for r in records}):
        experiment_id = client.experiment(name)
        known = client.published(experiment_id)
        for r in (x for x in records if x.experiment == name):
            # Les fichiers déjà joints à la main sont dans figures/<run>/ : ils suivent.
            r.artifacts += sorted((root / "figures" / r.name).glob("*.*")) + args.artifact
            run_id, digest = known.get(r.name, (None, None))
            if digest == r.digest():
                continue
            client.publish(experiment_id, r)
            if run_id:                            # remplacé : l'ancien va à la corbeille
                client.call("POST", "mlflow/runs/delete", {"run_id": run_id})
            sent += 1
    print(f"{sent} runs envoyés, {len(records) - sent} inchangés → {args.uri}")
    return 0
