"""Suivi MLflow (`pokeblue track`) et figures (`pokeblue visuals`), sans serveur ni ROM."""

import json

import pytest

from pokeblue.tools import track, visuals
from pokeblue.tools.track import Record, game_metrics


def test_game_metrics_rate_and_median():
    games = [{"milestones": {"get_starter": 200, "beat_brock": 8000}},
             {"milestones": {"get_starter": 220}}]
    metrics = {k: v for k, v, _ in game_metrics(games, "seul") if k != "seul/progression"}
    assert metrics["seul/parties"] == 2
    assert metrics["seul/get_starter"] == 1.0 and metrics["seul/beat_brock"] == 0.5
    assert metrics["seul_actions/get_starter"] == 210
    assert "seul/beat_misty" not in metrics                  # jamais atteint : pas de médiane


def test_digest_follows_content_and_files(tmp_path):
    figure = tmp_path / "f.png"
    figure.write_bytes(b"a")
    record = Record("x", "run", metrics=[("m", 1.0, 0)], artifacts=[figure])
    before = record.digest()
    assert record.digest() == before
    figure.write_bytes(b"b")
    assert record.digest() != before


def test_publish_skips_unchanged_and_replaces_changed(tmp_path, monkeypatch):
    """Relancer l'envoi ne crée pas de doublon ; un run modifié remplace l'ancien."""
    runs, deleted = {}, []

    class Fake(track.Mlflow):
        def experiment(self, name):
            return name

        def published(self, experiment_id):
            return {n: v for n, v in runs.items()}

        def publish(self, experiment_id, record):
            runs[record.name] = (f"id{len(deleted)}", record.digest())
            return runs[record.name][0]

        def call(self, method, path, body=None, **query):
            deleted.append(body["run_id"])
            return {}

    folder = tmp_path / "runs/student/essai"
    folder.mkdir(parents=True)

    def write(accuracy):
        part = {"accuracy": accuracy, "loss": 0.1}
        (folder / "metrics.json").write_text(json.dumps({
            "config": {"data": ["data/student/a"], "train_seeds": [0, 1], "epochs": 1},
            "history": [{"epoch": 1, "train": part, "val": part}]}))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(track, "Mlflow", Fake)
    import argparse
    args = argparse.Namespace(uri="http://x", only=None, artifact=[], dry_run=False)
    write(0.9)
    track.run(args)
    track.run(args)
    assert list(runs) == ["essai"] and deleted == []
    write(0.95)
    track.run(args)
    assert deleted == ["id0"]


def test_evaluations_named_by_seeds_are_published(tmp_path):
    part = {"accuracy": 0.9, "loss": 0.1}
    for name in ("obs", "obs-temoin"):
        folder = tmp_path / "runs/student" / name
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(json.dumps({
            "config": {"data": ["d"], "train_seeds": [0]}, "history": [{"epoch": 1, "train": part, "val": part}]}))
    evals = tmp_path / "logs/eval/student"
    evals.mkdir(parents=True)
    (evals / "obs-10-11.json").write_text(json.dumps([{"milestones": {"get_starter": 200}}, {"milestones": {}}]))
    (evals / "obs-temoin-10-11.json").write_text(json.dumps([{"milestones": {"get_starter": 200}}]))
    parties = {r.name: {k: v for k, v, _ in r.metrics} for r in track.student_records(tmp_path)}
    assert parties["obs"]["graines_10-11/get_starter"] == 0.5
    assert parties["obs-temoin"]["graines_10-11/parties"] == 1      # pas mélangé avec « obs »


def test_model_and_mandatory_events_are_published(tmp_path):
    folder = tmp_path / "runs/student/m"
    folder.mkdir(parents=True)
    (folder / "model.pt").write_bytes(b"poids")
    (folder / "metrics.json").write_text(json.dumps({"config": {"data": ["d"], "train_seeds": [0]}, "history": []}))
    evals = tmp_path / "logs/eval/student"
    evals.mkdir(parents=True)
    (evals / "m-1-2.json").write_text(json.dumps([
        {"milestones": {}, "events": {"EVENT_GOT_STARTER": 100, "EVENT_BEAT_BROCK": 900}},
        {"milestones": {}, "events": {"EVENT_GOT_STARTER": 100, "EVENT_GOT_TM34": 950}}]))
    record, = track.student_records(tmp_path)
    metrics = {k: v for k, v, _ in record.metrics}
    assert metrics["graines_1-2/evenements_obligatoires_max"] == 2      # la CT34 est facultative
    before = record.digest()
    assert "model.pt" in [p.name for p in record.artifacts]
    (folder / "model.pt").write_bytes(b"autres poids")
    assert record.digest() != before                                    # modèle changé : run renvoyé


def test_track_needs_a_server(tmp_path, monkeypatch):
    import argparse
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        track.run(argparse.Namespace(uri=None, only=None, artifact=[], dry_run=False))


def test_world_layout_is_consistent():
    """Chaque connexion, dans les deux sens, donne la même position relative."""
    from pokeblue.knowledge.maps import load_map

    layout = visuals.world_layout()
    assert layout["PALLET_TOWN"] == (0, 0) and layout["VIRIDIAN_CITY"][1] < 0
    for name in ("ROUTE_1", "VIRIDIAN_CITY", "ROUTE_2", "PEWTER_CITY", "ROUTE_3", "CERULEAN_CITY"):
        data, (x, y) = load_map(name), layout[name]
        for c in data.connections:
            ox, oy = layout[c.map]
            if c.direction in ("north", "south"):
                assert ox == x + 2 * c.offset, (name, c.map)
            else:
                assert oy == y + 2 * c.offset, (name, c.map)


def test_dashboard_page_embeds_the_evaluations(tmp_path):
    from pokeblue.tools.dashboard import render

    for name in ("vieux", "neuf"):
        (tmp_path / "runs/student" / name).mkdir(parents=True)
        (tmp_path / "runs/student" / name / "metrics.json").write_text("{}")
    evals = tmp_path / "logs/eval/student"
    evals.mkdir(parents=True)
    lost = {"seed": 1, "steps": 900, "success": False, "milestones": {"get_starter": 200}}
    won = {"seed": 2, "steps": 9000, "success": True, "milestones": {"get_starter": 200, "beat_brock": 9000}}
    (evals / "vieux.json").write_text(json.dumps([lost]))
    (evals / "neuf-1-2.json").write_text(json.dumps([lost, won]))
    page = render(tmp_path, "vieux", tmp_path / "figures/tableau.html", [tmp_path / "absent.json"], [])
    data = json.loads(page.split("const DATA = ")[1].split(";\nconst NS")[0])
    found = {m["name"]: m for m in data["models"]}
    assert len(found["neuf"]["games"]) == 2 and found["neuf"]["goal"] == "beat_brock"
    assert found["vieux"]["goal"] == "beat_brock" and data["teacher"] is data["run"] is None and data["media"] == []
