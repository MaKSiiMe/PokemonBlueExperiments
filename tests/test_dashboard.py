"""Tableau de bord : ce que la page reçoit du professeur."""

from pokeblue.tools.dashboard import DIAGRAMS, DOCS, IDS, diagrams, teacher, teacher_run, versions


def game(**changes) -> dict:
    return {"seed": 1, "steps": 44_000, "starter": "SQUIRTLE", "blackouts": 3, "failures": [{}, {}],
            "battles": {"wild": 100, "trainer": 120}, "final_levels": [60, 12], "events": {"EVENT_GOT_STARTER": 100},
            "milestones": {"beat_brock": 4_000, "beat_lt_surge": 16_000, "get_lapras": 31_000, "beat_champion": 44_000}} | changes


def test_teacher_games_keep_badges_and_counts():
    run = teacher_run([game(), game(seed=2, milestones={"beat_brock": 5_000})])
    first, second = run["games"]
    assert first["won"] and not second["won"] and first["starter"] == "Carapuce"
    assert first["at"] == {"beat_brock": 4_000, "beat_lt_surge": 16_000, "beat_champion": 44_000}
    assert (first["failures"], first["level"], run["events"]["games"]) == (2, 60, 2)
    assert teacher_run([]) is None


def test_teacher_curve_stops_where_the_student_does():
    curve = teacher([game()])
    assert curve["games"][0]["steps"] == 16_000 and curve["goal"] == IDS[-1]


def test_page_embeds_every_diagram_and_the_winning_versions():
    found = diagrams(DOCS / "tableau")
    assert len(found) == len(DIAGRAMS) and all(d["src"].startswith("data:image/svg+xml;base64,") for d in found)
    steps = [v["steps"] for v in versions(DOCS / "teacher_history.json")]
    assert steps == sorted(steps, reverse=True) and len(steps) >= 5
