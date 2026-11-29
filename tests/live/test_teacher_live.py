"""
Step 6.2 on the real server: the teacher plays whole battles through the squad manager, every step a SquadAction,
with no order dropped and none refused by the game (D18). Outcomes are printed, not asserted: how well the teacher
plays is measured on a suite (C13), not here
"""

import contextlib

import pytest
from support import TICKS, server_url

from openra_agent.agents import make_agent
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.presets import load_preset
from openra_agent.battle.rewards import RewardWeights
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.live_client import LiveGameClient
from openra_agent.eval.mixes import TRAINING_SEEDS, mix
from openra_agent.squads.action import SquadAction
from openra_agent.squads.manager import SquadManager, SquadStep

pytestmark = pytest.mark.live

MAX_STEPS = 500
TIMEOUT = 150.0  # battles here run long; parallel.py's MESSAGE_TIMEOUT
# fog_search, outnumbered_3v4_hunt, and one generated battle each of fog or clear x enemy hunts or holds, with eval_v1's
# objective hint and training seeds
BATTLES = [load_preset("fog_search"), load_preset("outnumbered_3v4_hunt"), *mix(1, TRAINING_SEEDS)]


@contextlib.contextmanager
def battles():
    client = LiveGameClient(server_url(), TICKS, write_oramap, message_timeout=TIMEOUT)
    try:
        yield BattleEnv(client, MAX_STEPS, RewardWeights())
    finally:
        client.close()


@pytest.mark.parametrize("battle", BATTLES, ids=lambda battle: battle.name)
def test_the_teacher_plays_a_whole_battle_through_the_squad_manager(battle):
    steps: list[SquadStep] = []
    manager = make_agent("teacher")
    assert isinstance(manager, SquadManager)
    manager.on_squad_action = steps.append
    with battles() as env:
        summary = play_battle(env, battle, manager, CommandsCodec())
        rejected = list(env.client.rejected)
    print(f"{battle.name}: {summary.outcome} in {summary.steps} steps, {summary.own_units_lost} units lost")
    assert summary.outcome in ("win", "lose", "draw")
    assert rejected == [] and summary.invalid_actions == 0, rejected
    assert manager.dropped == []
    assert steps and all(isinstance(step.action, SquadAction) for step in steps)
    assert sum(bool(step.commands) for step in steps) > 0  # it gave orders
