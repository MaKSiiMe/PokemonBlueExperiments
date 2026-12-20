"""Forge de combats (pokeblue.rl.forge) : formules pokered, équipe écrite, combat déclenché."""

import gzip
import json
from pathlib import Path

import pytest

from pokeblue.knowledge.gen1_data import MOVE_IDS, SPECIES, SPECIES_IDS, TRAINER_PARTIES
from pokeblue.rl.forge import (
    ForgedMon,
    calc_stat,
    exp_for_level,
    forge_battle,
    moves_at_level,
    party_bytes,
)
from pokeblue.state import ram_symbols as sym

BANK = Path("data/battles/baseline")


def test_growth_and_stats_known_values():
    # Bulbizarre niveau 5 (GROWTH_MEDIUM_SLOW) : 135 points d'expérience, 19 PV à DV nuls.
    assert exp_for_level("GROWTH_MEDIUM_SLOW", 5) == 135
    assert exp_for_level("GROWTH_MEDIUM_FAST", 50) == 125_000
    assert calc_stat(45, 0, 0, 5, is_hp=True) == 19
    assert calc_stat(49, 15, 65535, 100, is_hp=False) == 49 * 2 + 30 + 63 + 5


def test_moves_at_level_uses_learnset():
    bulbasaur = SPECIES_IDS["BULBASAUR"]
    assert moves_at_level(bulbasaur, 5) == list(SPECIES[bulbasaur].start_moves)
    assert MOVE_IDS["VINE_WHIP"] in moves_at_level(bulbasaur, 13)
    assert len(moves_at_level(SPECIES_IDS["VENUSAUR"], 60)) == 4


def test_party_bytes_layout():
    writes = party_bytes([ForgedMon("VENUSAUR", 55), ForgedMon("LAPRAS", 50)])
    assert writes[sym.W_PARTY_COUNT] == bytes([2])
    assert writes[sym.W_PARTY_SPECIES] == bytes([SPECIES_IDS["VENUSAUR"], SPECIES_IDS["LAPRAS"], 0xFF])
    second = writes[sym.W_PARTY_MON1 + sym.PARTYMON_STRUCT_LENGTH]
    assert len(second) == sym.PARTYMON_STRUCT_LENGTH and second[sym.MON_LEVEL] == 50
    hp = int.from_bytes(second[sym.MON_HP:sym.MON_HP + 2], "big")
    assert hp == int.from_bytes(second[sym.MON_MAXHP:sym.MON_MAXHP + 2], "big") > 0


def _overworld_state():
    for index in sorted(BANK.glob("seed_*/events/index.jsonl")):
        for line in reversed(index.read_text(encoding="utf-8").splitlines()):
            raw = json.loads(line)
            return gzip.decompress((index.parent / raw["file"]).read_bytes())
    pytest.skip(f"aucune sauvegarde d'événement dans {BANK} (pokeblue collect-battles)")


@pytest.mark.slow
def test_forged_league_battle_matches_pokered(rom_path):
    from pokeblue.emulator.core import TICKS_PER_ACTION, Emulator
    from pokeblue.state.game_state import GameState
    from pokeblue.state.mode_detector import Mode, detect_mode

    data = _overworld_state()
    with Emulator(rom_path) as emu:
        emu.load_state(data)
        for _ in range(60):                       # sortir d'un éventuel script
            emu.tick(TICKS_PER_ACTION)
            s = GameState.from_memory(emu.snapshot())
            if detect_mode(s) is Mode.OVERWORLD and not s.scripted:
                break
        forge_battle(emu, [ForgedMon("VENUSAUR", 55), ForgedMon("LAPRAS", 50)], "LORELEI", 1)
        from pokeblue.state.screen import Screen

        for _ in range(400):                      # intro du combat jusqu'au menu FIGHT
            s = GameState.from_memory(emu.snapshot())
            if s.battle and Screen(s.tilemap).contains_text("FIGHT"):
                break
            if s.battle and detect_mode(s) is Mode.BATTLE_ANIM:
                emu.act("a")
            else:
                emu.tick(TICKS_PER_ACTION)
        assert s.battle is not None and s.battle.is_trainer
        assert [mon.species for mon in s.party] == [SPECIES_IDS["VENUSAUR"], SPECIES_IDS["LAPRAS"]]
        first_species, first_level = TRAINER_PARTIES["LORELEI"][0][0]
        assert (s.battle.enemy.species, s.battle.enemy.level) == (first_species, first_level)
        assert s.battle.enemy_party_count == len(TRAINER_PARTIES["LORELEI"][0])
