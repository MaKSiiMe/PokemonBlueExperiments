"""Skills scriptés (Phase 3) sur des états construits à la main : contrat commun,
lecture des menus, choix d'attaque, politique de dialogue, macros de menu, stratégie."""

import dataclasses

import pytest

from pokeblue.knowledge.gen1_data import (
    CHARMAP,
    EVENT_IDS,
    ITEM_IDS,
    MAP_IDS,
    MOVE_IDS,
    SPECIES,
    SPECIES_IDS,
    TYPE_IDS,
)
from pokeblue.knowledge.navigation import Progress, Square
from pokeblue.knowledge.progression import milestone
from pokeblue.orchestrator.core import Orchestrator, goal_key
from pokeblue.orchestrator.strategy import (
    Strategy,
    hm_to_teach,
    needs_heal,
    sellable,
    tm_to_teach,
    unseen_ghosts,
)
from pokeblue.skills.base import BaseSkill, Goal, SkillStatus
from pokeblue.skills.battle import BattleSkill, ScriptedBattlePolicy, best_move_index, move_score
from pokeblue.skills.dialog import dialog_button
from pokeblue.skills.field import cave_squares
from pokeblue.skills.menu_reader import read_menu
from pokeblue.skills.menus import bag_button, item_label, quick_options
from pokeblue.skills.moves import crit_factor, move_power, slot_to_forget, worth_learning
from pokeblue.skills.navigation import NavigationSkill, direction_between
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import Battle, BattleMon, GameState, PartyMon, VisibleSprite
from pokeblue.state.mode_detector import Mode, detect_mode, steady_bgp
from pokeblue.state.screen import HEIGHT, WIDTH, Screen

# ── Fabriques ─────────────────────────────────────────────────────────────────


def screen(*lines: tuple[int, int, str]) -> bytes:
    """Tilemap vide (décor = tuile 0) avec du texte aux positions (x, y)."""
    tiles = bytearray(WIDTH * HEIGHT)
    for x, y, text in lines:
        for i, ch in enumerate(text):
            tiles[y * WIDTH + x + i] = CHARMAP[ch]
    return bytes(tiles)


def box(x: int, y: int, rows: list[str], width: int) -> list[tuple[int, int, str]]:
    out = [(x, y, "┌" + "─" * width + "┐")]
    for i, row in enumerate(rows):
        out.append((x, y + 1 + i, "│" + row.ljust(width) + "│"))
    out.append((x, y + 1 + len(rows), "└" + "─" * width + "┘"))
    return out


def mon(species="BULBASAUR", level=10, hp=30, max_hp=30, moves=("TACKLE",), pp=None, **kw) -> PartyMon:
    s = SPECIES[SPECIES_IDS[species]]
    ids = tuple(MOVE_IDS[m] for m in moves) + (0,) * (4 - len(moves))
    return PartyMon(species=SPECIES_IDS[species], level=level, hp=hp, max_hp=max_hp, status=0,
                    types=s.types, moves=ids, pp=pp or tuple(20 if m else 0 for m in ids),
                    attack=kw.get("attack", 20), defense=kw.get("defense", 20), speed=20,
                    special=kw.get("special", 20), exp=0)


def battle_mon(species, moves=("TACKLE",), pp=None, hp=30, level=10, **kw) -> BattleMon:
    p = mon(species, level=level, hp=hp, moves=moves, pp=pp, **kw)
    return BattleMon(species=p.species, level=level, hp=hp, max_hp=p.max_hp, status=0, types=p.types,
                     moves=p.moves, pp=p.pp, attack=p.attack, defense=p.defense, speed=20,
                     special=p.special, stat_mods=(7,) * 6)


def state(tilemap: bytes | None = None, party=(), bag=(), battle=None, **kw) -> GameState:
    fields = dict(
        map_id=0, x=5, y=5, facing=sym.SPRITE_FACING_DOWN, party=tuple(party), bag=tuple(bag),
        money=0, badges=0, event_flags=0, pokedex_owned=0, pokedex_seen=0, hidden_objects=0,
        status_flags1=0, player_starter=0, rival_starter=0, walk_bike_surf=0, sprites=(),
        battle=battle, tilemap=tilemap or bytes(WIDTH * HEIGHT), map_pal_offset=0, bgp=steady_bgp(0),
        obp0=0, lcd_on=True, window_y=0, joy_ignore=0,
    )
    fields.update(kw)
    return GameState(**fields)


# ── Contrat des skills ────────────────────────────────────────────────────────


class CountingSkill(BaseSkill):
    name = "counting"
    budget_steps = 3

    def _act(self, s):
        if self.goal.get("fail_at") == self.steps:
            self.fail("échec demandé")
        return "a"


def test_skill_contract_running_timeout_failure_success():
    s = state()
    skill = CountingSkill()
    skill.start(Goal("count"), s)
    assert skill.status(s) is SkillStatus.RUNNING
    for _ in range(3):
        assert skill.act(s) == "a"
    assert skill.status(s) is SkillStatus.TIMEOUT
    skill.start(Goal("count", {"fail_at": 2}), s)          # start() remet tout à zéro
    skill.act(s), skill.act(s)
    assert skill.status(s) is SkillStatus.FAILURE and skill.failure == "échec demandé"
    skill.start(Goal("count"), s)
    skill.done = True
    assert skill.status(s) is SkillStatus.SUCCESS


def test_every_orchestrated_skill_honours_the_contract():
    orch = Orchestrator()
    for skill in [*orch.skills.values(), orch.battle, orch.field_move]:
        assert skill.name and skill.budget_steps > 0
        for method in ("start", "act", "status"):
            assert callable(getattr(skill, method))


def test_goal_key_ignores_milestone_tag():
    a = Goal("navigate", {"map": "ROUTE_1", "milestone": "x"})
    assert goal_key(a) == goal_key(Goal("navigate", {"map": "ROUTE_1"}))


# ── Menus et dialogues ────────────────────────────────────────────────────────


def test_read_menu_and_press_towards():
    tiles = screen(*box(10, 0, ["", "▶POKéDEX", "", " POKéMON", "", " ITEM", "", " EXIT"], 8))
    menu = read_menu(Screen(tiles))
    assert [o.text for o in menu.options] == ["POKéDEX", "POKéMON", "ITEM", "EXIT"]
    assert menu.selected == 0
    assert menu.press_towards(menu.index_of("ITEM")) == "down"
    assert menu.press_towards(0) == "a"


def test_dialog_policy():
    text = box(0, 12, ["", "Do you want to", "", "give a nickname?"], 18)
    yes_no = box(14, 7, ["▶YES", "", " NO"], 4)
    s = state(screen(*text, *yes_no))
    assert detect_mode(s) is Mode.MENU
    assert dialog_button(s) == "down"                   # surnom → NON
    take = box(0, 12, ["", "Take this?"], 18)
    assert dialog_button(state(screen(*take, *yes_no))) == "a"     # sinon OUI
    nurse = box(0, 0, ["▶HEAL", "", " CANCEL"], 7)
    assert dialog_button(state(screen(*nurse))) == "a"
    assert dialog_button(state(screen(*box(0, 12, ["", "Hello!"], 18)))) == "a"   # texte
    assert dialog_button(state()) is None                                       # overworld


def test_item_labels_and_move_to_forget():
    assert item_label(ITEM_IDS["HM_CUT"]) == "HM01"
    assert item_label(ITEM_IDS["HM_SURF"]) == "HM03"
    assert item_label(ITEM_IDS["TM_MEGA_PUNCH"]) == "TM01"
    assert item_label(ITEM_IDS["DOME_FOSSIL"]) == "DOME FOSSIL"
    ivysaur = mon("IVYSAUR", moves=("TACKLE", "GROWL", "LEECH_SEED", "VINE_WHIP"))
    assert slot_to_forget(ivysaur) in (1, 2)          # une attaque de statut
    assert slot_to_forget(ivysaur) != 3


# ── Combat ────────────────────────────────────────────────────────────────────


def test_move_choice_uses_type_chart_pp_and_disable():
    user = battle_mon("BULBASAUR", moves=("TACKLE", "VINE_WHIP", "GROWL"))
    geodude = battle_mon("GEODUDE")
    assert move_score(MOVE_IDS["VINE_WHIP"], user, geodude) > move_score(MOVE_IDS["TACKLE"], user, geodude)
    assert best_move_index(user, geodude) == 1
    assert best_move_index(user, geodude, disabled_slot=1) == 0
    no_pp = dataclasses.replace(user, pp=(20, 0, 20, 0))
    assert best_move_index(no_pp, geodude) == 0
    gastly = battle_mon("GASTLY")
    assert move_score(MOVE_IDS["TACKLE"], user, gastly) == 0          # Normal → Spectre
    assert TYPE_IDS["GHOST"] in gastly.types


def test_high_critical_and_two_turn_moves_are_weighed():
    """Tranche et Tranch'Herbe font presque toujours un coup critique ; Lance-Soleil perd un tour."""
    lizard = battle_mon("CHARIZARD", level=50)
    assert move_power(MOVE_IDS["SLASH"], lizard) > move_power(MOVE_IDS["STRENGTH"], lizard)
    venusaur = battle_mon("VENUSAUR", level=50)
    assert move_power(MOVE_IDS["RAZOR_LEAF"], venusaur) > move_power(MOVE_IDS["SOLARBEAM"], venusaur)
    assert 1 < crit_factor(MOVE_IDS["TACKLE"], venusaur) < 1.2 < crit_factor(MOVE_IDS["RAZOR_LEAF"], venusaur) < 2


def test_a_new_move_keeps_type_coverage():
    """Dracaufeu garde Flammèche : quatre attaques Normal ne font rien aux Spectres."""
    lizard = mon("CHARMELEON", level=30, moves=("SCRATCH", "MEGA_PUNCH", "EMBER", "CUT"))
    slam = MOVE_IDS["BODY_SLAM"]
    assert slot_to_forget(lizard, slam) == 0 and worth_learning(lizard, slam)
    full = mon("CHARIZARD", level=46, moves=("SLASH", "BODY_SLAM", "EMBER", "CUT"))
    assert slot_to_forget(full, MOVE_IDS["FLAMETHROWER"]) == 2
    assert not worth_learning(full, MOVE_IDS["LEER"])


def test_a_benched_pokemon_learns_its_own_moves():
    """Dracaufeu gagne un niveau depuis le banc : l'attaque à oublier se choisit chez lui, pas
    chez Électhor. Le jeu refusait Force (CS) sans fin, 33 000 actions devant Olga."""
    bench = mon("CHARIZARD", level=55, moves=("EARTHQUAKE", "CUT", "EMBER", "STRENGTH"))
    party = [bench, mon("ZAPDOS", level=50, moves=("THUNDERSHOCK", "DRILL_PECK", "THUNDERBOLT"))]
    fight = Battle(kind=sym.TRAINER_BATTLE, battle_type=0, player=battle_mon("ZAPDOS", moves=("DRILL_PECK",)),
                   enemy=battle_mon("DEWGONG"), player_party_index=1, enemy_party_count=5)
    skill = BattleSkill()
    message = state(screen((1, 14, "CHARIZARD is"), (1, 16, "trying to learn")), party=party, battle=fight)
    skill.start(Goal("battle"), message)
    skill._note_learner(message)
    assert skill.learner == 0
    listed = state(screen(*box(4, 4, ["▶EARTHQUAKE", " CUT", " EMBER", " STRENGTH"], 14),
                          (1, 14, "Which move should"), (1, 16, "be forgotten?")), party=party, battle=fight)
    menu = read_menu(Screen(listed.tilemap))
    skill.learning = MOVE_IDS["FLAMETHROWER"]
    assert skill._menu(listed, Screen(listed.tilemap), menu) == "down"      # vers Flammèche
    skill.learning = MOVE_IDS["LEER"]
    assert skill._menu(listed, Screen(listed.tilemap), menu) == "b"         # rien à y gagner


def test_no_healing_when_nothing_can_hit():
    gengar = battle_mon("GENGAR", level=56)
    def wants(moves):
        fight = Battle(kind=sym.TRAINER_BATTLE, battle_type=0, player=battle_mon("VENUSAUR", hp=5, moves=moves),
                       enemy=gengar, player_party_index=0, enemy_party_count=1)
        return ScriptedBattlePolicy()._wants_heal(state(party=[mon(hp=5)], battle=fight,
                                                        bag=[(ITEM_IDS["HYPER_POTION"], 1)]), None)
    assert wants(("BODY_SLAM", "RAZOR_LEAF")) and not wants(("BODY_SLAM", "CUT"))


def test_battle_skill_flees_weak_wild_battles_and_fights_trainers():
    player = battle_mon("BULBASAUR", hp=5, moves=("TACKLE",))
    enemy = battle_mon("PIDGEY")
    main = box(8, 12, ["", "▶FIGHT  PKMN", "", " ITEM   RUN"], 10)
    kw = dict(player=player, enemy=enemy, player_party_index=0, enemy_party_count=1)
    wild = state(screen(*main), party=[mon(hp=5)],
                 battle=Battle(kind=sym.WILD_BATTLE, battle_type=0, **kw))
    skill = BattleSkill()
    skill.start(Goal("battle", {"flee_below": 0.25}), wild)
    assert detect_mode(wild) is Mode.BATTLE_MENU
    assert skill.act(wild) == "down"                    # vers RUN
    trainer = dataclasses.replace(wild, battle=Battle(kind=sym.TRAINER_BATTLE, battle_type=0, **kw))
    assert skill.act(trainer) == "a"                    # FIGHT


# ── Navigation ────────────────────────────────────────────────────────────────


def test_direction_between_handles_ledge_jumps():
    a = Square("ROUTE_1", 5, 5)
    assert direction_between(a, Square("ROUTE_1", 5, 7)) == "down"     # saut de corniche
    assert direction_between(a, Square("ROUTE_1", 4, 5)) == "left"
    assert direction_between(a, Square("ROUTE_1", 6, 6)) is None


# ── Stratégie ─────────────────────────────────────────────────────────────────


def test_needs_heal():
    assert not needs_heal(state(party=[mon(hp=30)]), 0.5)
    assert needs_heal(state(party=[mon(hp=10)]), 0.5)
    assert needs_heal(state(party=[mon(hp=30), mon("LAPRAS", hp=0)]), 0.1)
    assert needs_heal(state(party=[mon(moves=("TACKLE",), pp=(0, 0, 0, 0))]), 0.5)   # plus de PP


def test_hm_is_taught_once_badge_obtained():
    bag = [(ITEM_IDS["HM_CUT"], 1)]
    assert hm_to_teach(state(party=[mon()], bag=bag)) is None                 # pas de badge
    badge = 1 << sym.BIT_CASCADEBADGE
    goal = hm_to_teach(state(party=[mon()], bag=bag, badges=badge))
    assert goal == Goal("teach", {"item": "HM_CUT", "move": "CUT", "party_index": 0})
    assert hm_to_teach(state(party=[mon(moves=("CUT",))], bag=bag, badges=badge)) is None


def test_milestone_steps_follow_event_flags():
    from pokeblue.knowledge.gen1_data import EVENT_IDS
    starter = milestone("get_starter")
    assert starter.current_approach(Progress()) == {"map": "ROUTE_1"}
    followed = Progress(events=1 << EVENT_IDS["EVENT_FOLLOWED_OAK_INTO_LAB"])
    assert starter.current_approach(followed)["object"] == "OAKSLAB_BULBASAUR_POKE_BALL"
    surge = milestone("beat_lt_surge")
    assert surge.current_approach(Progress()) == {"skill": "trash_cans"}
    assert surge.current_approach(Progress(events=1 << EVENT_IDS["EVENT_2ND_LOCK_OPENED"])) is None


def test_strategy_starts_with_starter_and_trains_before_brock():
    strategy = Strategy()
    assert strategy.decide(state(map_id=0, x=10, y=16)) == Goal("options")       # texte rapide d'abord
    assert strategy.decide(state(map_id=0, x=10, y=16, options=quick_options(0))) == Goal(
        "navigate", {"map": "ROUTE_1", "milestone": "get_starter"})
    m = milestone("beat_brock")
    assert strategy.target_level(state(), m) == 14
    # Jalon courant : le starter (niveau conseillé 5) — on fuit une fois ce niveau atteint.
    assert strategy.battle_goal(state(party=[mon(level=3)]))["flee_wild"] is False
    assert strategy.battle_goal(state(party=[mon(level=5)]))["flee_wild"] is True


def test_ghosts_are_fled_without_the_scope_and_the_doll_is_kept():
    tower = dict(map_id=MAP_IDS["POKEMON_TOWER_3F"], x=5, y=5, party=[mon(level=5)])
    strategy = Strategy()
    assert unseen_ghosts(state(**tower)) and strategy.battle_goal(state(**tower))["flee_wild"]
    scope = state(**tower, bag=[(ITEM_IDS["SILPH_SCOPE"], 1)])
    assert not unseen_ghosts(scope)
    assert "POKE_DOLL" not in sellable(state(**tower, bag=[(ITEM_IDS["POKE_DOLL"], 1)]))


def test_tms_are_taught_once_to_the_right_pokemon():
    slam = [(ITEM_IDS["TM_BODY_SLAM"], 1)]
    fresh, taught = (state(party=[mon("CHARMELEON", moves=moves)], bag=slam)
                     for moves in (("SCRATCH",), ("SCRATCH", "BODY_SLAM")))
    assert tm_to_teach(fresh) == Goal("teach", {"item": "TM_BODY_SLAM", "move": "BODY_SLAM", "party_index": 0})
    assert "TM_BODY_SLAM" not in sellable(fresh)
    assert tm_to_teach(taught) is None and "TM_BODY_SLAM" in sellable(taught)


def test_a_pickup_out_of_reach_is_dropped():
    """D'Azuria, les corniches interdisent de revenir au Mont Sélénite : la partie s'arrêtait là."""
    done = {"get_starter", "rival_oaks_lab", "get_oaks_parcel", "get_pokedex", "beat_brock", "cross_mt_moon"}
    flags = sum(1 << EVENT_IDS[e] for e in {e for m in done for e in milestone(m).completes_when[0].get("events", ())})
    kw = dict(party=[mon("CHARMELEON", level=20)], event_flags=flags, badges=1 << sym.BIT_BOULDERBADGE,
              rival_starter=SPECIES_IDS["SQUIRTLE"])
    beside = state(map_id=MAP_IDS["MT_MOON_B2F"], x=13, y=7, **kw)
    assert Strategy().milestone(beside).id == "get_tm_mega_punch"
    gone = state(map_id=MAP_IDS["CERULEAN_POKECENTER"], x=3, y=3, **kw)
    assert Strategy().milestone(gone).id == "beat_cerulean_rival"


def test_rare_candies_wait_for_the_league():
    candy = dict(party=[mon("LAPRAS", level=15), mon("ZAPDOS", level=50)], bag=[(ITEM_IDS["RARE_CANDY"], 2)],
                 map_id=MAP_IDS["INDIGO_PLATEAU_LOBBY"], x=7, y=6, options=quick_options(0))
    strategy = Strategy()
    strategy.milestone = lambda state: milestone("beat_lorelei")
    strategy.shopping_goal = strategy.helper_goal = lambda state, m: None
    assert strategy.decide(state(**candy)) == Goal("medicine", {"item": "RARE_CANDY", "party_index": 1})
    strategy.milestone = lambda state: milestone("beat_blaine")
    assert strategy.decide(state(**candy, badges=0xFF)).kind != "medicine"


@pytest.mark.parametrize("kind", ["navigate", "heal", "train", "teach", "trash_cans", "wander", "dialog"])
def test_every_goal_kind_has_a_skill(kind):
    assert kind in Orchestrator().skills


def test_bag_is_located_from_any_known_line():
    """« S.S.TICKET » en tête de liste : le professeur descendait sans fin sur CANCEL."""
    bag = [(ITEM_IDS[i], 1) for i in ("ANTIDOTE", "POTION", "S_S_TICKET")] + [(ITEM_IDS["TM_MEGA_PUNCH"] + 27, 1)]
    tilemap = bytearray(screen(*box(4, 2, ["  S.S.TICKET", "", "  TM28", "", "  CANCEL", ""], 14)))
    tilemap[7 * WIDTH + 5] = CHARMAP["▶"]
    menu = read_menu(Screen(bytes(tilemap)))
    assert menu.options[menu.selected].text == "CANCEL"
    assert bag_button(menu, state(bag=bag), ITEM_IDS["POTION"]) == "up"
    assert bag_button(menu, state(bag=bag[:3]), ITEM_IDS["S_S_TICKET"]) == "up"


def test_navigation_walks_on_once_the_item_is_picked_up():
    """Forêt de Jade : l'Antidote ramassé restait dans les PNJ chargés, d'où des A sans fin."""
    forest = dict(map_id=MAP_IDS["VIRIDIAN_FOREST"], x=25, y=12, facing=sym.SPRITE_FACING_UP,
                  sprites=((5, 25, 11),))
    ball = VisibleSprite(x=25, y=11, picture=0x3D, facing=0)
    nav = NavigationSkill()
    there = state(visible_sprites=(ball,), **forest)
    nav.start(Goal("navigate", {"map": "VIRIDIAN_FOREST", "squares": [(25, 10)]}), there)
    first = nav.act(there)
    if (25, 11) in {(sq.x, sq.y) for sq in nav.path.squares}:   # le chemin passe par l'objet
        assert first == "a"
        assert nav.act(state(**forest)) == "up"
    else:
        pytest.fail("le chemin contourne l'objet : ce test ne vérifie plus rien")


@pytest.mark.parametrize("last", ("left", "right", None))
def test_navigation_pushes_towards_the_wall_from_a_warp_in_the_open(last):
    """Azuria, trou derrière la maison cambriolée : répéter le dernier pas faisait ressortir
    de la case, un va-et-vient sans fin (5 des 6 parties de l'élève rejouées)."""
    hole = state(map_id=MAP_IDS["CERULEAN_CITY"], x=27, y=9)
    nav = NavigationSkill()
    nav.start(Goal("navigate", {"map": "CERULEAN_TRASHED_HOUSE"}), hole)
    nav.last_button = last
    assert nav.act(hole) == "down"


def test_orchestrator_waits_while_the_map_is_changing():
    """La carte change une image avant les coordonnées : décider là faisait planter."""
    s = state(party=[mon(hp=5)], map_id=MAP_IDS["CERULEAN_TRASHED_HOUSE"], x=30, y=30)
    assert Orchestrator(Strategy()).step(s) is None


def test_only_way_is_retried_after_a_refused_step():
    """Le pont de la Route 24, dresseur battu à côté : un pas refusé ne ferme pas le passage."""
    nav = NavigationSkill()
    here = state(map_id=MAP_IDS["ROUTE_24"], x=10, y=25, sprites=((1, 11, 25), (2, 10, 28)))
    nav.start(Goal("navigate", {"map": "BILLS_HOUSE"}), here)
    assert [nav.act(here) for _ in range(8)] == ["up"] * 8


def test_never_trains_where_the_game_turns_encounters_off():
    """Mont Sélénite, salle des fossiles : 18 000 actions sans un seul combat."""
    here = state(map_id=MAP_IDS["MT_MOON_B2F"], x=12, y=8)
    squares = set(cave_squares(here, "MT_MOON_B2F"))
    assert squares and not squares & {(x, y) for x in range(11, 15) for y in range(5, 9)}


def test_a_is_not_pressed_while_the_start_menu_is_drawn(monkeypatch):
    """Pris pour un texte, le menu à moitié dessiné recevait un A : Pokédex, puis 120 actions perdues."""
    skill = BaseSkill()
    skill.start(Goal("field_move"), state())
    wanted = iter(["start", "a", "a"])
    monkeypatch.setattr(skill, "_act", lambda _: next(wanted))
    assert [skill.act(state()) for _ in range(3)] == ["start", None, "a"]


def test_item_skill_picks_the_floor_on_its_way(monkeypatch):
    """Sylphe, vers le Ronflex : le panneau de l'ascenseur était pris pour le sac, sans fin."""
    from pokeblue.skills import menus
    skill = menus.UseItemSkill()
    start = state(map_id=MAP_IDS["SILPH_CO_ELEVATOR"], x=3, y=1, bag=((ITEM_IDS["POKE_FLUTE"], 1),))
    skill.start(Goal("use_item", {"map": "ROUTE_12", "item": "POKE_FLUTE", "squares": [(10, 61)]}), start)
    skill.nav.menu_choice = "1F"
    monkeypatch.setattr(menus, "detect_mode", lambda _: Mode.MENU)
    monkeypatch.setattr(menus, "dialog_button", lambda _, choose=None: choose)
    assert skill.act(start) == "1F"
