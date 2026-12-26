"""L'élève (pokeblue.student) : observation, réseau, chargement des enregistrements."""

import json

import numpy as np
import pytest
from test_skills import mon, state

from pokeblue.knowledge.gen1_data import EVENT_IDS, ITEM_IDS
from pokeblue.rl.features import OBS_SIZE
from pokeblue.student.obs import (
    CORE_SIZE,
    N_ACTIONS,
    NOOP,
    TILES,
    VEC_SIZE,
    action_of,
    encode,
    extras,
)


def test_action_of_buttons_and_noop():
    assert action_of(None) == NOOP == N_ACTIONS - 1
    assert action_of("up") == 0 and action_of("a") == 4


def test_encode_shapes_and_event_flags():
    flag = EVENT_IDS["EVENT_GOT_STARTER"]
    s = state(party=[mon(hp=10, max_hp=20)], event_flags=1 << flag, badges=0b1)
    tiles, map_id, vec = encode(s, prev_action=3)
    assert tiles.shape == (TILES,) and tiles.dtype == np.uint8
    assert vec.shape == (VEC_SIZE,) and vec.dtype == np.float32
    assert vec.min() >= 0.0 and vec.max() <= 1.0
    battle = CORE_SIZE - OBS_SIZE
    assert vec[battle - N_ACTIONS + 3] == 1.0               # action précédente
    assert not vec[battle:CORE_SIZE].any()                  # hors combat
    assert vec.sum() > 3                                    # équipe, badge, drapeau, mode…


def test_model_forward():
    torch = pytest.importorskip("torch")
    from pokeblue.student.model import StudentNet

    logits, value = StudentNet()(torch.zeros(2, TILES, dtype=torch.uint8),
                                 torch.zeros(2, dtype=torch.uint8), torch.zeros(2, VEC_SIZE))
    assert logits.shape == (2, N_ACTIONS) and value.shape == (2,)


def test_load_splits_by_game_and_skips_failures(tmp_path):
    from pokeblue.student.train import load

    for seed, success in ((0, True), (1, False), (2, True)):
        n = 5 + seed
        np.savez(tmp_path / f"seed_{seed:03d}.npz", tiles=np.zeros((n, TILES), np.uint8),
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


def test_extended_model_plays_like_the_old_one():
    torch = pytest.importorskip("torch")
    from pokeblue.student.model import StudentNet
    from pokeblue.student.train import extend

    old, new = StudentNet(vec_size=CORE_SIZE), StudentNet()
    new.load_state_dict(extend(old.state_dict(), VEC_SIZE))
    tiles, maps, vecs = torch.randint(0, 255, (4, TILES)), torch.tensor([1, 2, 3, 4]), torch.rand(4, VEC_SIZE)
    assert torch.allclose(old(tiles, maps, vecs[:, :CORE_SIZE])[0], new(tiles, maps, vecs)[0], atol=1e-5)
