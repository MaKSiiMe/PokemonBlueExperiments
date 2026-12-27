"""Apprentissage (pokeblue.rl) : masque d'actions, politiques, observation, banque,
politique externe, et un combat réel dans BattleEnv si la ROM et une banque existent."""

import dataclasses
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from test_skills import battle_mon, box, mon, screen, state

from pokeblue.knowledge.gen1_data import ITEM_IDS
from pokeblue.rl.bank import BattleBank
from pokeblue.rl.battle_env import BattleEnvConfig, ExternalPolicy, fast_options
from pokeblue.rl.features import OBS_SIZE, encode
from pokeblue.skills.base import Goal
from pokeblue.skills.battle import (
    HEAL_ACTION,
    N_ACTIONS,
    RUN_ACTION,
    SWITCH_ACTIONS,
    BattleSkill,
    ScriptedBattlePolicy,
    action_mask,
)
from pokeblue.state import ram_symbols as sym
from pokeblue.state.game_state import Battle

BANK = Path("data/battles/baseline")


def battle_state(kind=sym.WILD_BATTLE, player_hp=30, party=None, bag=(), pp=None, tilemap=None):
    player = battle_mon("BULBASAUR", hp=player_hp, moves=("TACKLE", "GROWL"), pp=pp)
    enemy = battle_mon("PIDGEY")
    party = party or [mon(hp=player_hp, moves=("TACKLE", "GROWL")), mon("PIDGEY", hp=20)]
    return state(tilemap, party=party, bag=bag,
                 battle=Battle(kind=kind, battle_type=0, player=player, enemy=enemy,
                               player_party_index=0, enemy_party_count=1))


# ── Masque et politique scriptée ──────────────────────────────────────────────


def test_action_mask_moves_switch_heal_run():
    s = battle_state(player_hp=10, bag=[(ITEM_IDS["POTION"], 1)])
    mask = action_mask(s)
    assert len(mask) == N_ACTIONS
    assert mask[0] and mask[1] and not mask[2] and not mask[3]      # 2 attaques connues
    assert mask[SWITCH_ACTIONS[1]] and not mask[SWITCH_ACTIONS[0]]  # pas soi-même
    assert mask[HEAL_ACTION] and mask[RUN_ACTION]


def test_action_mask_trainer_no_run_full_hp_no_heal_struggle():
    s = battle_state(kind=sym.TRAINER_BATTLE, pp=(0, 0, 0, 0), bag=[(ITEM_IDS["POTION"], 1)])
    mask = action_mask(s)
    assert not mask[RUN_ACTION] and not mask[HEAL_ACTION]           # PV pleins
    assert mask[0] and not mask[1]                                   # sans PP : Lutte


def test_forced_switch_mask_only_switches():
    s = battle_state()
    mask = action_mask(s, forced_switch=True)
    assert [a for a, ok in enumerate(mask) if ok] == [SWITCH_ACTIONS[1]]


def test_scripted_policy_heals_then_flees_then_switches_or_attacks():
    policy = ScriptedBattlePolicy()
    low = battle_state(player_hp=5, bag=[(ITEM_IDS["POTION"], 1)])
    assert policy.decide(low, action_mask(low), Goal("battle", {"heal_below": 0.25}), False) == HEAL_ACTION
    no_item = battle_state(player_hp=5)
    goal = Goal("battle", {"flee_below": 0.25})
    assert policy.decide(no_item, action_mask(no_item), goal, False) == RUN_ACTION
    alone = battle_state(party=[mon(moves=("TACKLE", "GROWL"))])
    assert policy.decide(alone, action_mask(alone), goal, False) == 0          # TACKLE
    better = battle_state()       # Roucool : Charge de son type, et ne craint pas le type Vol
    assert policy.decide(better, action_mask(better), goal, False) == SWITCH_ACTIONS[1]


# ── Politique externe : le skill attend la décision ───────────────────────────


def test_external_policy_pauses_skill_until_action():
    main = box(8, 12, ["", "▶FIGHT  PKMN", "", " ITEM   RUN"], 10)
    s = battle_state(tilemap=screen(*main))
    policy = ExternalPolicy()
    skill = BattleSkill(policy)
    skill.start(Goal("battle"), s)
    assert skill.act(s) is None and policy.request is not None      # en attente
    assert policy.request[0] == action_mask(s)
    policy.action = RUN_ACTION
    assert skill.act(s) == "down" and policy.request is None         # vers RUN
    assert skill.decisions == 1


def test_external_policy_replaces_illegal_action():
    policy = ExternalPolicy()
    s = battle_state(kind=sym.TRAINER_BATTLE)
    policy.action = RUN_ACTION
    assert policy.decide(s, action_mask(s), None, False) == 0 and policy.illegal == 1


# ── Observation ───────────────────────────────────────────────────────────────


def test_encode_shape_range_and_flags():
    s = battle_state(player_hp=15)
    obs = encode(s, forced_switch=True, flee_wild=True)
    assert obs.shape == (OBS_SIZE,) and obs.dtype == np.float32
    assert np.isfinite(obs).all() and obs.min() >= -1.0 and obs.max() <= 2.0
    assert obs[-1] == 1.0                                            # fuite demandée
    assert np.count_nonzero(encode(dataclasses.replace(s, battle=None))) == 0


def test_fast_options_sets_animation_off_and_fast_text():
    opt = fast_options(0b00000011)                                   # texte moyen, animations ON
    assert opt >> sym.BIT_BATTLE_ANIMATION & 1
    assert opt & sym.TEXT_DELAY_MASK == sym.TEXT_DELAY_FAST


# ── Banque ────────────────────────────────────────────────────────────────────


def test_bank_load_filters_and_split(tmp_path):
    for seed, kinds in ((0, ["wild", "trainer"]), (1, ["wild"])):
        d = tmp_path / f"seed_{seed:03d}"
        d.mkdir()
        with open(d / "index.jsonl", "w") as f:
            for i, kind in enumerate(kinds):
                (d / f"{i:06d}.state.gz").write_bytes(gzip.compress(b"state"))
                f.write(json.dumps({"file": f"{i:06d}.state.gz", "seed": seed, "step": i,
                                    "map": "ROUTE_1", "kind": kind, "badges": 0,
                                    "milestone": None, "party": [["BULBASAUR", 5]]}) + "\n")
    bank = BattleBank.load(tmp_path)
    assert len(bank) == 3 and bank.entries[0].load() == b"state"
    assert len(BattleBank.load(tmp_path, seeds=[1])) == 1
    assert len(BattleBank.load(tmp_path, kinds=("trainer",))) == 1
    assert len(BattleBank.load(tmp_path, badges=[0])) == 3
    with pytest.raises(ValueError):
        BattleBank.load(tmp_path, badges=[1])
    with pytest.raises(ValueError):
        BattleBank.load(tmp_path, seeds=[7])


def test_env_config_from_dict():
    cfg = BattleEnvConfig.from_dict({"bank": "x", "kinds": ["wild"], "reward": {"win": 2.0}})
    assert cfg.kinds == ("wild",) and cfg.reward.win == 2.0 and cfg.reward.loss == -1.0


# ── Combat réel ───────────────────────────────────────────────────────────────


@pytest.mark.slow
def test_battle_env_plays_real_battles(rom_path):
    if not any(BANK.glob("seed_*/index.jsonl")):
        pytest.skip(f"banque absente : {BANK} (pokeblue collect-battles)")
    from gymnasium.utils.env_checker import check_env

    from pokeblue.rl.battle_env import BattleEnv

    env = BattleEnv(BattleEnvConfig(rom=rom_path, bank=str(BANK)), seed=3)
    try:
        check_env(env, skip_render_check=True)
        outcomes = set()
        for _ in range(3):
            env.reset()
            done = False
            while not done:
                mask = env.action_masks()
                _, reward, term, trunc, info = env.step(int(np.flatnonzero(mask)[0]))
                assert np.isfinite(reward)
                done = term or trunc
            outcomes.add(info.get("outcome", "truncated"))
        assert outcomes <= {"win", "loss", "escape", "truncated"} and env.policy.illegal == 0
    finally:
        env.close()


def test_all_fainted_ignores_mon_being_created():
    """Réception du starter : le Pokémon existe un instant avec 0 PV sur 0 (faux blackout)."""
    assert not state(party=[mon(hp=0, max_hp=0)]).all_fainted
    assert state(party=[mon(hp=0, max_hp=20)]).all_fainted


def test_bank_load_several_roots(tmp_path):
    for root, seed in (("a", 0), ("b", 100)):
        d = tmp_path / root / f"seed_{seed:03d}"
        d.mkdir(parents=True)
        (d / "x.state.gz").write_bytes(gzip.compress(b"s"))
        (d / "index.jsonl").write_text(json.dumps(
            {"file": "x.state.gz", "seed": seed, "step": 0, "map": "M", "kind": "trainer",
             "badges": 8 if seed else 0, "milestone": None, "party": []}) + "\n")
    bank = BattleBank.load([tmp_path / "a", str(tmp_path / "b")])
    assert sorted(e.seed for e in bank.entries) == [0, 100]
    assert [e.seed for e in BattleBank.load([tmp_path / "a", tmp_path / "b"], seeds=[100]).entries] == [100]


def test_revealed_moves_reads_enemy_announcements_and_skips_mirror_move():
    from pokeblue.knowledge.gen1_data import MOVE_IDS
    from pokeblue.rl.features import REVEALED_SIZE, RevealedMoves

    def shown(*lines):
        return battle_state(tilemap=screen(*box(0, 12, list(lines), 18)))

    rev = RevealedMoves()
    rev.observe(shown("", "Enemy PIDGEY", "", "used NIGHT SHADE!"))
    rev.observe(shown("", "Enemy PIDGEY", "", "used NIGHT SHADE!"))    # image suivante
    rev.observe(shown("", "BULBASAUR", "", "used TACKLE!"))            # notre attaque
    rev.observe(shown("", "Enemy PIDGEY", "", "used MIRROR MOVE!"))
    rev.observe(shown("", "Enemy PIDGEY", "", "used DOUBLE-EDGE!"))    # copiée : ignorée
    key = next(iter(rev.seen))
    assert rev.seen[key] == [MOVE_IDS["NIGHT_SHADE"], MOVE_IDS["MIRROR_MOVE"]]
    feats = rev.features(shown(""))
    assert len(feats) == REVEALED_SIZE and feats[0] == 1.0 and feats[5] == 1.0 and feats[10] == 0.0
