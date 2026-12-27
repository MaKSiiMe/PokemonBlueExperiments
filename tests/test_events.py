"""Événements obligatoires (knowledge.events) et leur suivi dans le tableau de bord."""

from pokeblue.knowledge.events import AREAS, data, game_events, goals
from pokeblue.knowledge.gen1_data import EVENT_IDS, EVENTS
from pokeblue.knowledge.progression import milestones


def by_status(status):
    return {e["id"] for e in game_events() if e["status"] == status}


def test_every_event_of_the_game_appears_once_in_a_known_area():
    ids = [e["id"] for e in game_events()]
    assert sorted(ids) == sorted(EVENTS.values()) and len(ids) == 507
    assert all(0 <= e["area"] < len(AREAS) and e["label"] for e in game_events())


def test_known_mandatory_and_optional_events():
    mandatory = by_status("mandatory")
    assert {"EVENT_GOT_STARTER", "EVENT_GOT_HM01", "EVENT_BEAT_ERIKA", "EVENT_GOT_POKE_FLUTE",
            "EVENT_BEAT_SILPH_CO_GIOVANNI", "EVENT_BEAT_ROUTE22_RIVAL_2ND_BATTLE",
            "EVENT_CINNABAR_GYM_GATE1_UNLOCKED", "EVENT_VICTORY_ROAD_3_BOULDER_ON_SWITCH2", "EVENT_BEAT_CHAMPION_RIVAL"} <= mandatory
    assert {"EVENT_GOT_BICYCLE", "EVENT_BEAT_ZAPDOS", "EVENT_GOT_HM05", "EVENT_BEAT_MEWTWO",
            "EVENT_GOT_TM34", "EVENT_BEAT_ROUTE22_RIVAL_1ST_BATTLE", "EVENT_GOT_MASTER_BALL"} <= by_status("optional")
    assert by_status("either") == {"EVENT_GOT_DOME_FOSSIL", "EVENT_GOT_HELIX_FOSSIL",
                                   "EVENT_BEAT_ROUTE12_SNORLAX", "EVENT_BEAT_ROUTE16_SNORLAX"}


def test_rocket_hideout_can_be_skipped():
    """Une Poképoupée remplace le Scope Sylphe : rien du Repaire n'est obligatoire."""
    hideout = {e["id"]: e for e in game_events() if "ROCKET_HIDEOUT" in e["id"] or "LIFT_KEY" in e["id"]}
    assert len(hideout) > 6 and all(e["status"] == "optional" for e in hideout.values())
    assert hideout["EVENT_BEAT_ROCKET_HIDEOUT_GIOVANNI"]["label"] == "Battre Giovanni au Repaire"
    assert "EVENT_BEAT_GHOST_MAROWAK" in by_status("mandatory")


def test_a_fight_that_can_be_lost_is_not_mandatory():
    """Le Rocket du pont donne la Pépite avant le combat : une partie a battu le Champion sans le vaincre."""
    assert "EVENT_BEAT_ROUTE24_ROCKET" in by_status("optional") and "EVENT_GOT_NUGGET" in by_status("mandatory")


def test_every_event_is_raised_somewhere_in_the_game():
    assert not by_status("unused")


def test_badges_are_all_mandatory():
    for m in milestones():
        for condition in m.completes_when:
            if condition.get("badges"):
                assert set(condition["events"]) <= by_status("mandatory"), m.id


def test_categories_do_not_overlap_and_only_name_real_events():
    d = data()
    groups = [set(d["story"]), set(d["trainers"]), set(d["doors"]), set(d["automatic"]),
              {e for pair in d["either"].values() for e in pair}, set(d["skippable"])]
    assert sum(map(len, groups)) == len(set.union(*groups)) and set.union(*groups) <= set(EVENT_IDS)
    assert len(goals()) == len({e["goal"] for e in game_events() if e["status"] in ("mandatory", "either")})
    assert len(goals()) == sum(map(len, groups[:3])) + len(d["either"])


def test_event_rates_count_either_choice_once_and_skip_old_evaluations():
    from pokeblue.tools.dashboard import event_rates

    assert event_rates([{"seed": 1, "milestones": {}}]) is None
    games = [{"events": {"EVENT_GOT_STARTER": 100, "EVENT_GOT_DOME_FOSSIL": 900}},
             {"events": {"EVENT_GOT_STARTER": 200, "EVENT_GOT_HELIX_FOSSIL": 700, "EVENT_GOT_TM34": 5}}]
    found = event_rates(games)
    assert found["games"] == 2 and found["goals"] == found["best"] == 2      # départ et un fossile
    assert found["rates"]["EVENT_GOT_STARTER"] == [2, 150] and found["rates"]["EVENT_GOT_TM34"] == [1, 5]
