"""L'élève (pokeblue.student) : observation, réseau, chargement des enregistrements."""

import json

import numpy as np
import pytest
from test_skills import battle_mon, box, mon, screen, state

from pokeblue.knowledge.gen1_data import EVENT_IDS, ITEM_IDS
from pokeblue.rl.features import OBS_SIZE
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import Battle, VisibleSprite
from pokeblue.state.mode_detector import Mode, detect_mode
from pokeblue.student.obs import (
    CELLS,
    COLS,
    CORE_SIZE,
    FULL_SIZE,
    MEMORY_SIZE,
    N_ACTIONS,
    N_IDS,
    NOOP,
    SCREEN_SIZE,
    TILES,
    V2_SIZE,
    VEC_SIZE,
    action_of,
    encode,
    extras,
    full,
)


def test_action_of_buttons_and_noop():
    assert action_of(None) == NOOP == N_ACTIONS - 1
    assert action_of("up") == 0 and action_of("a") == 4


def test_encode_shapes_and_event_flags():
    flag = EVENT_IDS["EVENT_GOT_STARTER"]
    s = state(party=[mon(hp=10, max_hp=20)], event_flags=1 << flag, badges=0b1)
    tiles, map_id, vec = encode(s, prev_action=3)
    assert tiles.shape == (SCREEN_SIZE,) and tiles.dtype == np.uint8
    assert vec.shape == (VEC_SIZE,) and vec.dtype == np.float32
    assert vec.min() >= 0.0 and vec.max() <= 1.0
    battle = CORE_SIZE - OBS_SIZE
    assert vec[battle - N_ACTIONS + 3] == 1.0               # action précédente
    assert not vec[battle:CORE_SIZE].any()                  # hors combat
    assert vec.sum() > 3                                    # équipe, badge, drapeau, mode…


def test_model_forward():
    torch = pytest.importorskip("torch")
    from pokeblue.student.model import StudentNet

    logits, value = StudentNet()(torch.zeros(2, SCREEN_SIZE, dtype=torch.uint8),
                                 torch.zeros(2, dtype=torch.uint8), torch.zeros(2, VEC_SIZE))
    assert logits.shape == (2, N_ACTIONS) and value.shape == (2,)


def test_load_splits_by_game_and_skips_failures(tmp_path):
    from pokeblue.student.train import load

    for seed, success in ((0, True), (1, False), (2, True)):
        n = 5 + seed
        np.savez(tmp_path / f"seed_{seed:03d}.npz", tiles=np.zeros((n, SCREEN_SIZE), np.uint8),
                 maps=np.zeros(n, np.uint8), vecs=np.zeros((n, VEC_SIZE), np.float16),
                 labels=np.full(n, NOOP, np.uint8))
        (tmp_path / f"seed_{seed:03d}.json").write_text(json.dumps({"success": success}))
    data = load([str(tmp_path)], [0, 1, 2])
    assert len(data["labels"]) == 5 + 7                     # la partie échouée est écartée
    assert len(load([str(tmp_path)], [0, 1, 2], only_success=False)["labels"]) == 18


def test_teacher_is_told_which_button_was_really_pressed():
    """DAgger : l'élève tient la manette ; le professeur ne doit pas se croire bloqué."""
    from pokeblue.orchestrator.core import Orchestrator
    from pokeblue.skills.navigation import NavigationSkill

    orch = Orchestrator()
    orch.executed("up")                                     # aucun skill actif
    orch.active = NavigationSkill()
    orch.executed("up")                                     # skill pas encore démarré
    orch.active.last_button = "left"
    orch.executed("left")
    assert orch.active.last_button == "left"                # son bouton a été joué
    orch.executed("up")
    assert orch.active.last_button is None                  # un autre : pas un blocage


def test_usable_drops_wandering_and_old_dagger_waits(tmp_path):
    from pokeblue.student.train import OVERWORLD_COLUMN, SCRIPTED_COLUMN, usable

    vecs = np.zeros((3, VEC_SIZE), np.float16)
    vecs[:, OVERWORLD_COLUMN] = 1
    vecs[2, SCRIPTED_COLUMN] = 1                            # scène scriptée : attendre est juste
    data = {"vecs": vecs, "labels": np.array([NOOP, 0, NOOP], np.uint8)}
    npz = tmp_path / "seed_000.npz"
    for student_actions, expected in ((0, [True, True, True]), (9, [False, True, True])):
        npz.with_suffix(".json").write_text(json.dumps({"student_actions": student_actions}))
        assert usable(npz, data).tolist() == expected
    data["valid"] = np.array([True, False, True])
    assert usable(npz, data).tolist() == [True, False, True]


def test_scripted_and_overworld_columns_match_encode():
    from pokeblue.student.train import OVERWORLD_COLUMN, SCRIPTED_COLUMN

    free, held = encode(state())[2], encode(state(joy_ignore=0xFF))[2]
    assert free[OVERWORLD_COLUMN] == 1 and free[SCRIPTED_COLUMN] == 0 and held[SCRIPTED_COLUMN] == 1


def test_extras_separate_values_around_teacher_thresholds():
    """1 465 ¥ et 1 500 ¥, 2 et 3 Potions, 0 PP : des entrées entières diffèrent."""
    potion = ITEM_IDS["POTION"]
    base = dict(party=[mon(level=13)], money=1465, bag=[(potion, 2)])
    ref = extras(state(**base))
    for change in ({"money": 1500}, {"bag": [(potion, 3)]}, {"party": [mon(level=14)]},
                   {"party": [mon(level=13, pp=(0, 0, 0, 0))]}):
        assert np.abs(extras(state(**(base | change))) - ref).max() == 1.0, change


@pytest.mark.parametrize("old_size", (CORE_SIZE, V2_SIZE, FULL_SIZE, MEMORY_SIZE))
def test_extended_model_plays_like_the_old_one(old_size):
    torch = pytest.importorskip("torch")
    from pokeblue.student.model import StudentNet
    from pokeblue.student.train import extend

    old, new = StudentNet(vec_size=old_size), StudentNet()
    new.load_state_dict(extend(old.state_dict(), new))
    tiles, maps, vecs = torch.randint(0, 255, (4, SCREEN_SIZE)), torch.tensor([1, 2, 3, 4]), torch.rand(4, VEC_SIZE)
    tiles[:, TILES + CELLS:TILES + 2 * CELLS] %= 5          # orientations : 0 à 4
    assert torch.allclose(old(tiles, maps, vecs)[0], new(tiles, maps, vecs)[0], atol=1e-5)


def test_npc_in_the_way_changes_the_observation():
    """Océane, 1er pont : PNJ à gauche ou non, l'ancienne observation était identique."""
    npc = VisibleSprite(x=4, y=6, picture=9, facing=sym.SPRITE_FACING_RIGHT)
    free, blocked = state(x=5, y=6), state(x=5, y=6, visible_sprites=(npc,))
    (t0, _, v0), (t1, _, v1) = encode(free), encode(blocked)
    assert np.array_equal(t0[:TILES], t1[:TILES]) and np.array_equal(v0[:V2_SIZE], v1[:V2_SIZE])
    left = TILES + 4 * COLS + 3                             # à gauche du joueur (case 4, 4)
    assert t1[left] == 9 and t1[left + CELLS] == 4 and not t0[TILES:TILES + 2 * CELLS].any()
    assert v1[V2_SIZE:V2_SIZE + 4].tolist() == [0, 0, 1, 0]  # haut, bas, gauche, droite


def test_sprites_off_screen_and_in_battle_are_ignored():
    far = VisibleSprite(x=40, y=5, picture=9, facing=0)
    near = VisibleSprite(x=6, y=5, picture=9, facing=0)
    fight = Battle(kind=sym.WILD_BATTLE, battle_type=0, player=battle_mon("BULBASAUR"),
                   enemy=battle_mon("PIDGEY"), player_party_index=0, enemy_party_count=0)
    for s in (state(visible_sprites=(far,)), state(visible_sprites=(near,), battle=fight)):
        assert not encode(s)[0][TILES:TILES + 2 * CELLS].any()


def test_stat_drops_and_identities_are_visible_in_battle():
    import dataclasses

    enemy = battle_mon("PIDGEY", level=12)
    lowered = dataclasses.replace(battle_mon("BULBASAUR"), stat_mods=(4, 7, 7, 7, 5, 7))
    fight = Battle(kind=sym.TRAINER_BATTLE, battle_type=0, player=lowered, enemy=enemy,
                   player_party_index=0, enemy_party_count=1, trainer_class=7)
    base = state(party=[mon()], battle=dataclasses.replace(fight, player=battle_mon("BULBASAUR")))
    low = state(party=[mon()], battle=fight)
    assert np.array_equal(encode(base)[2][:V2_SIZE], encode(low)[2][:V2_SIZE])      # le défaut d'avant
    assert full(low).sum() == pytest.approx(full(base).sum() + 3 / 6 + 2 / 6)
    ids = encode(low)[0][-N_IDS:]
    assert ids[0] == mon().species and ids[6] == enemy.species and ids[-3] == 7


def test_full_values_stay_in_range_and_follow_hidden_objects():
    s = state(party=[mon(attack=999)] * 6, hidden_objects=0b101, pokedex_owned=(1 << 151) - 1,
              towns_visited=(1 << 16) - 1, repel_steps=255, safari_steps=600, status_flags1=0xFF)
    values = full(s)
    assert values.shape == (FULL_SIZE - V2_SIZE,) and values.min() >= 0 and values.max() <= 1
    assert values[4:7].tolist() == [1, 0, 1]


def test_searched_trash_cans_are_remembered_like_a_player_would():
    from pokeblue.knowledge.gen1_data import MAP_IDS
    from pokeblue.skills.puzzles import FIRST_LOCK, TrashCanMemory

    gym = dict(map_id=MAP_IDS["VERMILION_GYM"], facing=sym.SPRITE_FACING_LEFT)
    text = screen(*box(0, 12, [""] * 4, 18))
    memory = TrashCanMemory()

    def search(x, y, lock=False):                           # face à la poubelle (x, y), puis texte fermé
        flags = 1 << FIRST_LOCK if lock else 0
        for tilemap in (text, text, None):
            vec = encode(state(tilemap, x=x + 1, y=y, event_flags=flags, **gym), NOOP, memory)[2]
        return vec[FULL_SIZE:MEMORY_SIZE]

    assert detect_mode(state(text, **gym)) is Mode.DIALOG
    assert not encode(state(**gym), NOOP, memory)[2][FULL_SIZE:MEMORY_SIZE].any()
    assert np.flatnonzero(search(1, 7)).tolist() == [0]
    assert np.flatnonzero(search(1, 9)).tolist() == [0, 1] and memory.options()[0] == 2
    assert np.flatnonzero(search(1, 11, lock=True)).tolist() == [15 + 2, 30]
    assert memory.options() == [1, 5, 0]
    assert np.flatnonzero(search(1, 9)).tolist() == [30]     # mauvaise poubelle : tout est remis à zéro
    assert memory.options()[:3] == [0, 2, 4]
    search(1, 7)
    encode(state(map_id=0), NOOP, memory)                   # sorti de l'arène
    assert not memory.tried


def test_possible_trash_cans_are_shown_where_they_stand():
    from pokeblue.knowledge.gen1_data import MAP_IDS
    from pokeblue.skills.puzzles import TrashCanMemory

    gym = dict(map_id=MAP_IDS["VERMILION_GYM"], x=2, y=9)
    memory = TrashCanMemory()
    left, right = 4 * COLS + 3, 4 * COLS + 5                # cases voisines du joueur (4, 4)

    def grid(**kw):
        return encode(state(**(gym | kw)), NOOP, memory)[2][MEMORY_SIZE:]

    assert grid()[left] == grid()[right] == 1
    memory.tried.add(1)                                     # la poubelle (1, 9)
    assert grid()[left] == 0 and grid()[right] == 1
    assert grid(x=4)[left] == 1 and not grid(map_id=0).any()


def test_learning_rate_decays_to_zero(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from pokeblue.student.train import StudentTrainConfig, train

    for seed in range(4):
        np.savez(tmp_path / f"seed_{seed:03d}.npz", tiles=np.zeros((8, SCREEN_SIZE), np.uint8),
                 maps=np.zeros(8, np.uint8), vecs=np.zeros((8, VEC_SIZE), np.float16),
                 labels=np.full(8, NOOP, np.uint8))
        (tmp_path / f"seed_{seed:03d}.json").write_text(json.dumps({"success": True}))
    rates, step = [], torch.optim.AdamW.step
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self, *a, **k: (
        rates.append(self.param_groups[0]["lr"]), step(self, *a, **k))[1])
    train(StudentTrainConfig(data=[str(tmp_path)], train_seeds=[0, 1, 2], val_seeds=[3], epochs=2,
                             files_per_chunk=1, device="cpu", out=str(tmp_path / "run")))
    assert len(rates) == 6 and rates[0] == 3e-4 and rates == sorted(rates, reverse=True) and rates[-1] < 3e-5
