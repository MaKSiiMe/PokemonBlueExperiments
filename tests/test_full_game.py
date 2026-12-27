"""De Céladopole au Champion (sans ROM) : ce qui bloquait le professeur, cas par cas."""

import dataclasses

import pytest
from test_skills import battle_mon, box, mon, screen, state

from pokeblue.knowledge.gen1_data import EVENT_IDS, ITEM_IDS, MAP_IDS, MOVE_IDS, SPECIES_IDS
from pokeblue.knowledge.maps import load_map
from pokeblue.knowledge.navigation import Navigator, Progress, Square, holes
from pokeblue.knowledge.progression import next_milestone
from pokeblue.knowledge.puzzles import puzzle
from pokeblue.orchestrator.strategy import Strategy, needs_heal, sellable, tm_to_teach
from pokeblue.skills.base import Goal
from pokeblue.skills.battle import BattleSkill, healing_item, matchup
from pokeblue.skills.dialog import dialog_button
from pokeblue.skills.field import cave_squares, nearest_nurse
from pokeblue.skills.menus import BuySkill, item_label
from pokeblue.skills.moves import slot_to_forget
from pokeblue.skills.navigation import NavigationSkill
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import Battle
from pokeblue.state.mode_detector import Mode, detect_mode

ALL_BADGES = 0xFF
HEAVY = mon("LAPRAS", level=15, moves=("SURF", "STRENGTH"))     # porteur de Surf et Force


def flags(*events: str) -> int:
    return sum(1 << EVENT_IDS[e] for e in events)


def unsolved(*events: str) -> Navigator:
    """Tout est fait, sauf ces événements ; aucun rocher encore tombé."""
    every = (1 << sym.NUM_EVENTS) - 1
    return Navigator(dataclasses.replace(Progress.everything(), events=every & ~flags(*events),
                                         hidden_objects=0))


# ── Cartes ────────────────────────────────────────────────────────────────────


def test_dead_warp_of_silph_co_is_never_used():
    """SILPH_CO_1F (16, 10) figure dans les warps mais aucune tuile de tapis ne l'active."""
    nav = Navigator(Progress.everything())
    data = load_map("SILPH_CO_1F")
    assert data.warp_at(16, 10) is not None
    assert nav.warp_push(nav.grid("SILPH_CO_1F"), 16, 10) is None


def test_every_boulder_can_reach_its_switch():
    for rock in puzzle("boulders"):                # dans l'ordre : le précédent ouvre le passage
        nav = unsolved(rock["event"])
        if rock.get("after"):
            continue                              # ce rocher tombe de l'étage du dessus
        name = rock["map"]
        grid = nav.grid(name)
        doorsteps = [Square(name, w.x, w.y) for w in grid.data.warps]
        assert any(nav.push_plan(start, boulder, tuple(rock["target"]))
                   for boulder in grid.boulders for start in doorsteps), rock["event"]


def test_boulder_door_is_avoided_when_another_way_exists():
    """Route Victoire 2F, au retour du Plateau : la porte à rocher ne s'ouvre que de l'autre
    côté ; le chemin par le 3F, à peine plus long, est libre."""
    here = state(map_id=MAP_IDS["VICTORY_ROAD_2F"], x=23, y=13, badges=ALL_BADGES, party=[HEAVY])
    skill = NavigationSkill()
    skill.start(Goal("navigate", {"map": "INDIGO_PLATEAU"}), here)
    skill.act(here)
    doors = Navigator.from_state(here).grid("VICTORY_ROAD_2F").doors
    assert skill.detour is None and "VICTORY_ROAD_3F" in skill.path.maps
    assert not any((sq.x, sq.y) in doors for sq in skill.path.squares if sq.map == "VICTORY_ROAD_2F")


def test_boulder_doors_of_other_floors_are_not_an_alternative():
    """Route Victoire 1F, porte refermée derrière soi : éviter celles du 2F en repassant par
    celle du 1F, impossible à rouvrir de ce côté, bloquait 5 parties complètes sur 10."""
    rocks = tuple((o.index, o.x, o.y) for o in load_map("VICTORY_ROAD_1F").objects
                  if o.sprite == "SPRITE_BOULDER")
    here = state(map_id=MAP_IDS["VICTORY_ROAD_1F"], x=10, y=12, badges=ALL_BADGES, party=[HEAVY],
                 sprites=rocks)
    skill = NavigationSkill()
    skill.start(Goal("navigate", {"maps": ["INDIGO_PLATEAU_LOBBY", "VIRIDIAN_POKECENTER"]}), here)
    skill.act(here)
    assert skill.path.maps[-1] == "INDIGO_PLATEAU_LOBBY"


def test_surf_from_the_edge_of_a_map():
    """Cramois'Île → Route 21 : la rive est la dernière rangée de la carte."""
    shore = state(map_id=MAP_IDS["CINNABAR_ISLAND"], x=12, y=0, facing=sym.SPRITE_FACING_UP,
                  badges=ALL_BADGES, party=[HEAVY])
    skill = NavigationSkill()
    skill.start(Goal("navigate", {"map": "ROUTE_21", "squares": [(12, 80)]}), shore)
    assert skill.act(shore) is None and skill.needs_field_move == "SURF"
    skill.start(Goal("navigate", {"map": "ROUTE_21", "squares": [(12, 80)]}), shore)
    assert skill.act(dataclasses.replace(shore, walk_bike_surf=2)) == "up"      # surfe déjà


def test_nurse_behind_a_locked_door_does_not_count():
    """Sylphe SARL 9F sans la Carte Magnétique : l'infirmière de l'étage est hors d'atteinte."""
    here = dict(map_id=MAP_IDS["SILPH_CO_9F"], x=17, y=15, status_flags1=0xFF, party=[HEAVY],
                hidden_objects=-1)           # gardes de l'entrée écartés
    nurse = nearest_nurse(state(**here))
    assert nurse is not None and nurse != "SILPH_CO_9F"
    assert nearest_nurse(state(bag=[(ITEM_IDS["CARD_KEY"], 1)], **here)) == "SILPH_CO_9F"


def test_training_in_caves_only_where_it_is_safe():
    s = state(party=[mon()])
    cave = cave_squares(s, "VICTORY_ROAD_2F")
    data = load_map("VICTORY_ROAD_2F")
    assert cave and not {(w.x, w.y) for w in data.warps} & set(cave)
    assert not set(holes()["VICTORY_ROAD_3F"]) & set(cave_squares(s, "VICTORY_ROAD_3F"))
    assert cave_squares(s, "POKEMON_TOWER_4F") == []        # spectres
    assert cave_squares(s, "MT_MOON_POKECENTER") == []      # pas de Pokémon sauvages


def test_league_starts_over_outside_its_rooms():
    """Après une défaite, les événements de la Ligue restent levés jusqu'au hall."""
    won = flags("EVENT_BEAT_LORELEIS_ROOM_TRAINER_0", "EVENT_BEAT_BRUNOS_ROOM_TRAINER_0")
    inside = state(map_id=MAP_IDS["AGATHAS_ROOM"], event_flags=won)
    outside = state(map_id=MAP_IDS["INDIGO_PLATEAU"], event_flags=won)
    assert Progress.from_state(inside).events == won
    assert Progress.from_state(outside).events == 0


# ── Menus ─────────────────────────────────────────────────────────────────────


def test_elevator_list_scrolls_down_to_a_hidden_floor():
    floors = state(screen(*box(0, 0, ["▶1F", "", " 2F", "", " 3F", "", " 4F"], 6)))
    assert dialog_button(floors, choose="5F") == "down"
    assert dialog_button(floors, choose="1F") == "a"


@pytest.mark.parametrize(("item", "button"), [("REVIVE", "down"), ("FULL_RESTORE", "down"), ("ULTRA_BALL", "a")])
def test_shop_list_scrolls_to_the_wanted_item(item, button):
    shop = state(screen(*box(4, 2, ["", "▶ULTRA BALL", "", " GREAT BALL"], 14)), money=50_000)
    skill = BuySkill()
    skill.start(Goal("buy", {"map": "INDIGO_PLATEAU_LOBBY", "clerk": "INDIGOPLATEAULOBBY_CLERK",
                             "item": item}), shop)
    assert skill.act(shop) == button


def test_pokedex_entry_after_a_capture_waits_for_a_button():
    kw = dict(player=battle_mon("VENUSAUR"), enemy=battle_mon("ZAPDOS"), player_party_index=0,
              enemy_party_count=1)
    entry = state(screen((9, 2, "ZAPDOS"), (2, 8, "№145")), party=[mon()],
                  battle=Battle(kind=sym.WILD_BATTLE, battle_type=0, **kw))
    assert detect_mode(entry) is Mode.BATTLE_ANIM


def test_hidden_machines_are_never_forgotten():
    lapras = mon("LAPRAS", moves=("SURF", "STRENGTH", "BLIZZARD", "BODY_SLAM"))
    assert slot_to_forget(lapras) in (2, 3)


# ── Combat ────────────────────────────────────────────────────────────────────


def test_healing_item_is_the_weakest_sufficient_one():
    bag = [(ITEM_IDS[i], 1) for i in ("FULL_RESTORE", "SUPER_POTION", "HYPER_POTION")]
    hurt = [mon(hp=60, max_hp=100)]
    assert healing_item(state(party=hurt, bag=bag)) == ITEM_IDS["SUPER_POTION"]
    dying = [mon(hp=1, max_hp=200)]
    assert healing_item(state(party=dying, bag=bag)) in (ITEM_IDS["HYPER_POTION"], ITEM_IDS["FULL_RESTORE"])
    assert healing_item(state(party=dying)) is None


def test_matchup_prefers_the_right_types():
    gyarados = battle_mon("GYARADOS", level=60)
    zapdos = mon("ZAPDOS", level=55, moves=("THUNDERBOLT",))
    venusaur = mon("VENUSAUR", level=55, moves=("RAZOR_LEAF",))
    assert matchup(zapdos, gyarados) > 2 * matchup(venusaur, gyarados)


def test_master_ball_is_kept_for_its_target():
    main = box(8, 12, ["", "▶FIGHT  PKMN", "", " ITEM   RUN"], 10)

    def facing(species):
        kw = dict(player=battle_mon("VENUSAUR"), enemy=battle_mon(species), player_party_index=0,
                  enemy_party_count=1)
        return state(screen(*main), party=[mon("VENUSAUR")], bag=[(ITEM_IDS["MASTER_BALL"], 1)],
                     battle=Battle(kind=sym.WILD_BATTLE, battle_type=0, **kw))
    for species, button, ball in (("ZAPDOS", "down", ITEM_IDS["MASTER_BALL"]), ("PIKACHU", "a", None)):
        skill = BattleSkill()
        skill.start(Goal("battle", {"catch": ["ZAPDOS", "MASTER_BALL"]}), facing(species))
        assert skill.act(facing(species)) == button      # ITEM, ou FIGHT
        assert skill.throwing == ball


# ── Stratégie ─────────────────────────────────────────────────────────────────


def test_thunderbolt_is_kept_for_zapdos_then_taught():
    bag = [(ITEM_IDS["TM_THUNDERBOLT"], 1), (ITEM_IDS["TM_BIDE"], 1), (ITEM_IDS["REVIVE"], 1)]
    before = state(party=[mon("VENUSAUR")], bag=bag)
    assert sellable(before) == ["TM_BIDE"] and tm_to_teach(before) is None
    caught = state(party=[mon("VENUSAUR"), mon("ZAPDOS")], bag=bag)
    assert tm_to_teach(caught) == Goal("teach", {"item": "TM_THUNDERBOLT", "move": "THUNDERBOLT",
                                                 "party_index": 1})
    learnt = state(party=[mon("ZAPDOS", moves=("THUNDERBOLT",))], bag=bag)
    assert sellable(learnt) == ["TM_THUNDERBOLT", "TM_BIDE"]


def test_utility_pokemon_do_not_send_the_team_to_the_nurse():
    lead = mon("VENUSAUR", level=55, hp=150, max_hp=150)
    assert not needs_heal(state(party=[lead, dataclasses.replace(HEAVY, hp=5)]), 0.5)
    assert needs_heal(state(party=[lead, mon("ZAPDOS", level=52, hp=5)]), 0.5)


def test_between_league_battles_the_bag_replaces_the_nurse():
    lead = mon("VENUSAUR", level=58, hp=150, max_hp=150)
    down = mon("ZAPDOS", level=55, hp=0, max_hp=170)
    bag = [(ITEM_IDS["FULL_RESTORE"], 5), (ITEM_IDS["REVIVE"], 1)]
    room = dict(map_id=MAP_IDS["AGATHAS_ROOM"], badges=ALL_BADGES)
    strategy = Strategy()
    assert strategy._league_medicine(state(party=[lead, down], bag=bag, **room)) == \
        Goal("medicine", {"item": "REVIVE", "party_index": 1})
    weak = dataclasses.replace(down, hp=60)
    assert strategy._league_medicine(state(party=[lead, weak], bag=bag, **room)) == \
        Goal("medicine", {"item": "FULL_RESTORE", "party_index": 1})
    assert strategy._league_medicine(state(party=[lead], bag=bag, **room)) is None


def test_data_used_by_the_strategy_exists():
    assert {"ZAPDOS", "LAPRAS"} <= set(SPECIES_IDS) and "THUNDERBOLT" in MOVE_IDS
    assert item_label(ITEM_IDS["REVIVE"]) == "REVIVE"
    assert next_milestone(state()).id == "get_starter"
