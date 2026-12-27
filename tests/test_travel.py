"""Aller vite (sans ROM) : options, achats par lot, vélo, Vol, Repousse, porteurs de CS."""

import dataclasses

import pytest
from test_skills import battle_mon, box, mon, screen, state

from pokeblue.emulator.core import ACTIONS, LONG, Emulator
from pokeblue.knowledge.experience import exp_for_level, wild_danger, wild_exp
from pokeblue.knowledge.gen1_data import ITEM_IDS, MAP_IDS, SPECIES, SPECIES_IDS
from pokeblue.knowledge.maps import load_map
from pokeblue.knowledge.navigation import bike_allowed, can_fly, fly_towns
from pokeblue.knowledge.progression import milestone
from pokeblue.knowledge.trainers import trainer_team
from pokeblue.orchestrator.core import IDLE_LIMIT, Orchestrator
from pokeblue.orchestrator.strategy import (
    SEEK_TRIES,
    Strategy,
    fighters,
    helper_move,
    helper_species,
    outmatched,
    sellable,
    short_of_pp,
)
from pokeblue.skills.base import Goal
from pokeblue.skills.battle import BattleSkill
from pokeblue.skills.dialog import dialog_button
from pokeblue.skills.menus import (
    BuySkill,
    FieldItemSkill,
    FieldMoveSkill,
    OptionsSkill,
    quick_options,
)
from pokeblue.skills.navigation import NavigationSkill
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import Battle
from pokeblue.state.mode_detector import Mode, detect_mode, steady_bgp
from pokeblue.student.obs import action_of

BIRD = mon("PIDGEY", level=20, moves=("GUST", "FLY"))
THUNDER = 1 << sym.BIT_THUNDERBADGE
FAST = quick_options(0)


def towns(*names: str) -> int:
    return sum(1 << MAP_IDS[n] for n in names)


def walking(skill_goal: dict, use_repel: bool = False, **kw) -> tuple[NavigationSkill, str | None]:
    here = state(**kw)
    skill = NavigationSkill()
    skill.start(Goal("navigate", skill_goal), here)
    skill.use_repel = use_repel
    return skill, skill.act(here)


# ── Options et boutique ───────────────────────────────────────────────────────


def options_screen(cursor_row: int, cursor_x: int = 1) -> bytes:
    lines = [*box(0, 0, ["TEXT SPEED", "", " FAST  MEDIUM SLOW"], 18),
             *box(0, 5, ["BATTLE ANIMATION", "", " ON       OFF"], 18),
             *box(0, 10, ["BATTLE STYLE", "", " SHIFT    SET"], 18), (2, 16, "CANCEL")]
    return screen(*lines, (cursor_x, cursor_row, "▶"))


@pytest.mark.parametrize(("row", "x", "button"), [
    (3, 7, "left"), (3, 1, "down"),          # texte : MEDIUM → FAST, puis ligne suivante
    (8, 1, "right"), (8, 10, "down"),        # animations : ON → OFF
    (13, 1, "right"), (16, 1, "up"),         # style : SHIFT → SET ; CANCEL trop tôt
])
def test_options_are_set_line_by_line(row, x, button):
    skill = OptionsSkill()
    here = state(options_screen(row, x), options=3)
    skill.start(Goal("options"), here)
    assert skill.act(here) == button


def test_options_screen_is_left_once_set():
    skill = OptionsSkill()
    here = state(options_screen(13, 10), options=FAST)
    skill.start(Goal("options"), here)
    assert skill.act(here) == "b"


def test_quick_options_are_stable():
    assert quick_options(FAST) == FAST
    assert FAST & sym.TEXT_DELAY_MASK == sym.TEXT_DELAY_FAST


@pytest.mark.parametrize(("shown", "button"), [(1, "up"), (8, "a"), (9, "down")])
def test_a_whole_batch_is_bought_at_once(shown, button):
    skill = BuySkill()
    shop = state(screen(*box(4, 2, ["", "▷POKé BALL"], 14), *box(7, 9, [f"×{shown:02d}  ¥1600"], 11)), money=50_000)
    skill.start(Goal("buy", {"map": "VERMILION_MART", "clerk": "VERMILIONMART_CLERK", "item": "POKE_BALL",
                             "quantity": 8}), shop)
    skill.talked = True
    assert skill.act(shop) == button


def test_batch_is_limited_by_the_money():
    skill = BuySkill()
    shop = state(money=700)
    skill.start(Goal("buy", {"map": "VERMILION_MART", "clerk": "VERMILIONMART_CLERK", "item": "POKE_BALL",
                             "quantity": 8}), shop)
    assert skill._to_buy(shop) == ("POKE_BALL", 3)


def test_poke_ball_is_found_despite_its_accent():
    """« POKé BALL » : le professeur remontait sans fin dans la liste de la boutique."""
    skill = BuySkill()
    shop = state(screen(*box(4, 2, ["", "▶POKé BALL", "", " POTION"], 14)), money=5_000)
    skill.start(Goal("buy", {"map": "VERMILION_MART", "clerk": "VERMILIONMART_CLERK", "item": "POKE_BALL"}), shop)
    assert skill.act(shop) == "a"


def test_naming_keyboard_opened_by_mistake_is_left():
    """Avec le texte rapide, un A de trop répondait OUI au surnom de Salamèche."""
    keys = screen((4, 0, "CHARMANDER"), (4, 1, "NICKNAME?"), *box(0, 4, ["▶A B C D E F G H I"], 18))
    assert dialog_button(state(keys)) == "start"


# ── Vélo ──────────────────────────────────────────────────────────────────────


def test_bicycle_is_used_outside_only():
    assert bike_allowed("ROUTE_12") and bike_allowed("UNDERGROUND_PATH_NORTH_SOUTH") and bike_allowed("ROUTE_23")
    assert not bike_allowed("CELADON_MART_1F") and not bike_allowed("POKEMON_TOWER_3F")


def test_bicycle_is_asked_for_a_long_way_then_rides_two_squares():
    kw = dict(map_id=MAP_IDS["ROUTE_17"], x=9, y=10, party=[mon()], bag=[(ITEM_IDS["BICYCLE"], 1)])
    skill, button = walking({"map": "ROUTE_18"}, **kw)
    assert button is None and skill.needs_field_move == "BICYCLE"
    skill, button = walking({"map": "ROUTE_18"}, **kw, walk_bike_surf=1)
    assert skill.needs_field_move is None and button == "down" + LONG


def test_no_double_step_at_the_end_of_a_straight_line():
    kw = dict(map_id=MAP_IDS["ROUTE_17"], x=9, y=10, party=[mon()], walk_bike_surf=1)
    skill, button = walking({"map": "ROUTE_17", "squares": [[9, 11]]}, **kw)
    assert button == "down"


def test_long_press_is_a_direction_for_the_student():
    assert [action_of(b + LONG) for b in ACTIONS[:4]] == [action_of(b) for b in ACTIONS[:4]]


@pytest.mark.parametrize("button", ["a2", "left3", "2"])
def test_unknown_buttons_are_refused(button):
    with pytest.raises(ValueError, match="bouton inconnu"):
        Emulator.act(None, button)


def test_bicycle_menu_ends_on_the_saddle():
    skill = FieldItemSkill()
    bag = [(ITEM_IDS["BICYCLE"], 1)]
    skill.start(Goal("field_item", {"item": "BICYCLE"}), state(bag=bag))
    assert skill.act(state(bag=bag)) == "start"
    assert skill.act(state(bag=bag, walk_bike_surf=1)) is None and skill.done


# ── Vol ───────────────────────────────────────────────────────────────────────


def test_fly_needs_the_badge_and_a_bird():
    assert can_fly(state(party=[mon(), BIRD], badges=THUNDER))
    assert not can_fly(state(party=[mon(), BIRD]))
    assert not can_fly(state(party=[mon()], badges=THUNDER))


def test_landing_squares_are_free_and_only_in_visited_towns():
    visited = fly_towns(state(towns_visited=towns("PALLET_TOWN", "SAFFRON_CITY")))
    assert set(visited.values()) == {"PALLET_TOWN", "SAFFRON_CITY"}
    for square in fly_towns(state(towns_visited=(1 << 11) - 1)):
        assert load_map(square.map).in_bounds(square.x, square.y)


def test_flies_to_the_town_that_saves_the_most():
    kw = dict(map_id=MAP_IDS["PALLET_TOWN"], x=5, y=6, party=[mon(), BIRD], badges=0xFF,
              event_flags=(1 << sym.NUM_EVENTS) - 1,
              hidden_objects=(1 << 256) - 1)
    skill, button = walking({"map": "CERULEAN_GYM"}, **kw, towns_visited=towns("PEWTER_CITY", "CERULEAN_CITY"))
    assert button is None and (skill.needs_field_move, skill.fly_town) == ("FLY", "CERULEAN_CITY")
    skill, _ = walking({"map": "OAKS_LAB"}, **kw, towns_visited=towns("PALLET_TOWN", "CERULEAN_CITY"))
    assert skill.needs_field_move is None


def test_fly_map_is_browsed_until_the_right_town():
    skill = FieldMoveSkill()
    goal = Goal("field_move", {"move": "FLY", "town": "CERULEAN_CITY"})
    skill.start(goal, state(party=[BIRD]))
    assert skill.act(state(screen((0, 0, "To LAVENDER TOWN")), party=[BIRD])) == "up"
    assert skill.act(state(screen((0, 0, "To CERULEAN CITY")), party=[BIRD])) == "a"
    assert skill.act(state(party=[BIRD], map_id=MAP_IDS["PALLET_TOWN"])) is None and not skill.done
    assert skill.act(state(party=[BIRD], map_id=MAP_IDS["CERULEAN_CITY"])) is None and skill.done


# ── Repousse ──────────────────────────────────────────────────────────────────


def test_repel_only_against_weaker_wild_pokemon():
    kw = dict(map_id=MAP_IDS["MT_MOON_1F"], x=14, y=35, bag=[(ITEM_IDS["REPEL"], 2)])
    goal = {"map": "MT_MOON_B2F"}
    strong, weak = [mon(level=30)], [mon(level=8)]
    assert walking(goal, True, party=strong, **kw)[0].needs_field_move == "REPEL"
    assert walking(goal, True, party=weak, **kw)[0].needs_field_move is None        # sans effet
    assert walking(goal, False, party=strong, **kw)[0].needs_field_move is None     # entraînement
    assert walking(goal, True, party=strong, repel_steps=40, **kw)[0].needs_field_move is None


def test_repels_are_not_sold():
    assert sellable(state(bag=[(ITEM_IDS["SUPER_REPEL"], 3), (ITEM_IDS["NUGGET"], 1)])) == ["NUGGET"]


# ── Porteurs de CS et combats défavorables ────────────────────────────────────


def test_helper_is_needed_only_for_a_move_nobody_can_learn():
    cut = [(ITEM_IDS["HM_CUT"], 1)]
    cascade = 1 << sym.BIT_CASCADEBADGE
    assert helper_move(state(party=[mon("WARTORTLE")], bag=cut, badges=cascade)) == "CUT"
    assert helper_move(state(party=[mon("WARTORTLE")], bag=cut)) is None                  # pas encore utilisable
    assert helper_move(state(party=[mon("IVYSAUR")], bag=cut, badges=cascade)) is None
    fly = [(ITEM_IDS["HM_FLY"], 1)]
    assert helper_move(state(party=[mon("IVYSAUR")], bag=fly, badges=THUNDER)) == "FLY"
    assert helper_move(state(party=[mon("IVYSAUR"), BIRD], bag=fly, badges=THUNDER)) is None
    assert "PIDGEY" in helper_species("FLY") and "BELLSPROUT" in helper_species("CUT")


def test_ball_is_thrown_at_any_wanted_species():
    main = screen(*box(8, 12, ["▶FIGHT", "", " ITEM  RUN"], 10))
    bag = [(ITEM_IDS["GREAT_BALL"], 2)]
    for species, ball in (("PIDGEY", ITEM_IDS["GREAT_BALL"]), ("RATTATA", None)):
        fight = Battle(kind=1, battle_type=0, player=battle_mon("IVYSAUR"), enemy=battle_mon(species),
                       player_party_index=0, enemy_party_count=0, player_disabled_slot=-1,
                       player_volatile=0, enemy_volatile=0, trainer_class=0)
        here = state(main, party=[mon("IVYSAUR")], bag=bag, battle=fight)
        skill = BattleSkill()
        skill.start(Goal("battle", {"catch": [("PIDGEY", "SPEAROW"), ("POKE_BALL", "GREAT_BALL")]}), here)
        skill.act(here)
        assert skill.throwing == ball


def test_captured_helper_is_not_a_fighter():
    team = [mon("IVYSAUR", level=25), BIRD]
    assert fighters(state(party=team)) == team[:1]


def test_bad_matchup_is_postponed():
    """Salamèche perdait 40 fois de suite contre Ondine : il va d'abord gagner des niveaux ailleurs."""
    kw = dict(map_id=MAP_IDS["CERULEAN_CITY"], badges=1 << sym.BIT_BOULDERBADGE, options=FAST,
              rival_starter=SPECIES_IDS["SQUIRTLE"])
    misty = milestone("beat_misty")
    fire = state(party=[mon("CHARMELEON", level=20, moves=("EMBER", "SCRATCH"))], **kw)
    grass = state(party=[mon("IVYSAUR", level=20, moves=("VINE_WHIP", "TACKLE"))], **kw)
    assert outmatched(fire, misty) and not outmatched(grass, misty)
    late = milestone("beat_viridian_giovanni")
    fire_late = state(party=[mon("CHARIZARD", level=50, moves=("EMBER", "SLASH"))], **kw)
    assert not outmatched(fire_late, late)            # si haut, un niveau coûte plus cher qu'une défaite
    strategy = Strategy()
    assert strategy.target_level(fire, misty) == strategy.target_level(grass, misty) + strategy.config.outmatched_margin


def test_each_defeat_raises_the_target_level():
    kw = dict(map_id=MAP_IDS["CERULEAN_CITY"], badges=1 << sym.BIT_BOULDERBADGE, options=FAST)
    here = state(party=[mon("IVYSAUR", level=20, moves=("VINE_WHIP",))], **kw)
    strategy = Strategy()
    m = strategy.milestone(here)
    before = strategy.target_level(here, m)
    strategy.defeated(here)
    assert strategy.target_level(here, m) == before + strategy.config.defeat_margin


def test_only_a_lost_trainer_battle_counts_as_a_defeat():
    def lost(kind: int, times: int = 1) -> int:
        fight = Battle(kind=kind, battle_type=0, player=battle_mon("IVYSAUR", hp=0), enemy=battle_mon("RATTATA"),
                       player_party_index=0, enemy_party_count=1, player_disabled_slot=-1,
                       player_volatile=0, enemy_volatile=0, trainer_class=1)
        orch = Orchestrator()
        for _ in range(times):
            orch.step(state(party=[mon("IVYSAUR", hp=0)], battle=fight))
        return sum(orch.strategy.defeats.values())

    assert lost(kind=1) == 0                                   # Pokémon sauvage
    assert lost(kind=2) == 1
    assert lost(kind=2, times=5) == 1                          # la même défaite, encore à l'écran


# ── Entraînement ──────────────────────────────────────────────────────────────


def training(species: str, level: int, map_name: str, x: int, y: int, **kw) -> str | None:
    exp = exp_for_level(SPECIES[SPECIES_IDS[species]].growth_rate, level)
    here = state(map_id=MAP_IDS[map_name], x=x, y=y, event_flags=(1 << sym.NUM_EVENTS) - 1,
                 hidden_objects=(1 << 256) - 1, party=[dataclasses.replace(mon(species, level=level), exp=exp)], **kw)
    return Strategy().training_map(here, until=level + 3)


def test_training_goes_where_the_level_comes_fastest():
    """Un Dracaufeu de niveau 53 s'entraînait sur la Route 1, contre des Roucool de niveau 3."""
    far = training("CHARIZARD", 53, "VIRIDIAN_CITY", 23, 26)
    assert wild_exp(far) > 5 * wild_exp("ROUTE_1")
    assert training("BULBASAUR", 6, "VIRIDIAN_CITY", 23, 26) in ("ROUTE_1", "ROUTE_2", "ROUTE_22")


def rival_near(level: int, beaten=(), **kw):
    exp = exp_for_level(SPECIES[SPECIES_IDS["VENUSAUR"]].growth_rate, level)
    here = state(map_id=MAP_IDS["ROUTE_13"], x=51, y=10, event_flags=sum(1 << e for e in beaten),
                 party=[dataclasses.replace(mon("VENUSAUR", level=level), exp=exp)], **kw)
    return Strategy().trainer_to_fight(here, level + 3)


def test_trains_against_road_trainers_weaker_than_the_team():
    """Une Route 13 pleine de dresseurs de niveau 29 vaut mieux que son herbe."""
    first = rival_near(38)
    assert first is not None and first.map == "ROUTE_13"
    second = rival_near(38, beaten=[first.event])
    assert second is not None and second.event != first.event
    weak = rival_near(20)
    assert weak is None or max(m.level for m in trainer_team(*weak.object.trainer)) < 20


def test_a_trainer_who_does_not_react_is_left_alone():
    strategy, exp = Strategy(), exp_for_level(SPECIES[SPECIES_IDS["VENUSAUR"]].growth_rate, 38)
    party = [dataclasses.replace(mon("VENUSAUR", level=38), exp=exp)]
    first = strategy.trainer_to_fight(state(map_id=MAP_IDS["ROUTE_13"], x=51, y=10, party=party), 41)
    seen = state(map_id=MAP_IDS[first.map], x=first.squares[0].x, y=first.squares[0].y, party=party)
    assert strategy.trainer_to_fight(seen, 41) != first


def test_never_trains_in_the_safari_zone_nor_against_stronger_types():
    assert not training("VENUSAUR", 45, "FUCHSIA_CITY", 19, 28).startswith("SAFARI_ZONE")
    assert wild_danger("DIGLETTS_CAVE", mon("PIKACHU").types) > wild_danger("DIGLETTS_CAVE", mon("PIDGEY").types)


# ── Situations rencontrées ────────────────────────────────────────────────────


def test_teleport_pad_just_used_is_left_before_being_taken_again():
    """Arène de Safrania : arrivé sur une dalle, le professeur attendait 1 500 actions dessus."""
    skill, button = walking({"map": "SAFFRON_MART"}, map_id=MAP_IDS["SAFFRON_GYM"], x=19, y=17, party=[mon()],
                            event_flags=(1 << sym.NUM_EVENTS) - 1, hidden_objects=(1 << 256) - 1)
    assert len(skill.path) > 1 and button in ("up", "left", "right", "down")


def test_options_are_left_alone_during_the_league():
    """Le jeu remet lui-même les animations avant le Champion (scripts/ChampionsRoom.asm)."""
    here = dict(party=[mon(level=60)], options=FAST & 0x7F)
    assert Strategy().decide(state(map_id=MAP_IDS["CHAMPIONS_ROOM"], **here)).kind != "options"
    assert Strategy().decide(state(map_id=MAP_IDS["PALLET_TOWN"], **here)).kind == "options"


def test_a_purchase_waits_until_there_is_money_for_it():
    """Ruiné par ses défaites, le professeur redemandait sans fin une boisson à 200 ¥."""
    drink = milestone("get_drink")
    bag = tuple((ITEM_IDS[i], 1) for i in ("S_S_TICKET", "HM_CUT", "HM_FLY", "BICYCLE"))
    here = state(money=drink.cost, bag=bag, badges=0xFF, map_id=MAP_IDS["CELADON_CITY"],
                 event_flags=(1 << sym.NUM_EVENTS) - 1, party=[mon("BLASTOISE", level=60)])
    assert Strategy().milestone(here).id == "get_drink"
    poor = dataclasses.replace(here, money=drink.cost - 1)
    assert Strategy().milestone(poor).id == "get_lapras"


def test_poison_flash_in_a_dark_cave_is_not_a_transition():
    """Grotte sans Flash : la couleur 0 reste effacée après le clignotement du poison."""
    dark = 2 * 3                                                 # wMapPalOffset d'une carte sombre
    steady = steady_bgp(dark)
    cave = state(map_id=MAP_IDS["ROCK_TUNNEL_1F"], party=[mon()], map_pal_offset=dark, bgp=steady & 0b11111100)
    assert cave.bgp != steady and detect_mode(cave) is Mode.OVERWORLD
    assert detect_mode(dataclasses.replace(cave, bgp=0)) is Mode.TRANSITION


def test_a_message_on_the_border_of_two_maps_is_closed():
    """Carapuce mort du poison en changeant de route : 40 000 actions devant le message."""
    border = dict(map_id=MAP_IDS["ROUTE_24"], x=14, y=load_map("ROUTE_24").square_height, party=[mon(hp=0)])
    text = screen(*box(0, 12, ["", "WARTORTLE", "", "fainted!"], 18))
    assert Orchestrator().step(state(tilemap=text, **border)) == "a"
    orch = Orchestrator()
    pressed = [orch.step(state(**border)) for _ in range(IDLE_LIMIT)]
    assert pressed == [None] * (IDLE_LIMIT - 1) + ["b"]         # on attend, mais jamais sans fin


def test_league_shopping_waits_for_the_level():
    """Au moindre gain, il quittait son entraînement pour une seule potion au Plateau Indigo."""
    def shop(level: int) -> str | None:
        events = (1 << sym.NUM_EVENTS) - 1
        here = state(map_id=MAP_IDS["INDIGO_PLATEAU_LOBBY"], x=7, y=8, money=9000, event_flags=events,
                     party=[mon("VENUSAUR", level=level)], bag=((ITEM_IDS["HYPER_POTION"], 9), (ITEM_IDS["REVIVE"], 3)))
        goal = Strategy().shopping_goal(here, milestone("beat_lorelei"))
        return goal and goal["item"]

    assert shop(60) == "FULL_RESTORE"
    assert shop(45) is None


def test_gives_up_on_a_trainer_it_cannot_get_closer_to():
    strategy, exp = Strategy(), exp_for_level(SPECIES[SPECIES_IDS["VENUSAUR"]].growth_rate, 38)
    here = state(map_id=MAP_IDS["ROUTE_13"], x=51, y=10,
                 party=[dataclasses.replace(mon("VENUSAUR", level=38), exp=exp)])
    asked = [strategy.trainer_to_fight(here, 41) for _ in range(SEEK_TRIES + 2)]
    assert asked[0] == asked[SEEK_TRIES] and asked[-1] != asked[0]


def test_the_move_that_matters_needs_pp_before_a_leader():
    """Pierre : arrivé sans PP de Flammèche, Reptincel griffait un Onix à 2 PV par coup."""
    def short(ember: int, scratch: int = 30) -> bool:
        lead = mon("CHARMELEON", level=18, moves=("SCRATCH", "EMBER"), pp=(scratch, ember, 0, 0), attack=32, special=32)
        return short_of_pp(state(party=[lead]), milestone("beat_brock"))

    assert short(0) and short(4)
    assert not short(25) and not short(25, scratch=0)
