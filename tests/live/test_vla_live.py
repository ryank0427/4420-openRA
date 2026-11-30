"""
C23 on the real server: a trained checkpoint plays a whole val_v1 battle through the squad manager, with no order
refused. Needs the vla extra, a GPU, and OA_VLA_CHECKPOINT set to a pretrained_model folder from `oa train`.
How well it plays is measured on suites (C22, C24), not here; the time per decision is printed
"""

import os
import time

import pytest
from support import TICKS, server_url

from openra_agent.agents import make_agent
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.rewards import RewardWeights
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.live_client import LiveGameClient
from openra_agent.eval.suite import load_suite
from openra_agent.squads.action import SquadAction
from openra_agent.squads.manager import SquadStep

pytestmark = pytest.mark.live

CHECKPOINT = os.environ.get("OA_VLA_CHECKPOINT")


@pytest.mark.skipif(not CHECKPOINT, reason="set OA_VLA_CHECKPOINT to a pretrained_model folder from oa train")
def test_a_checkpoint_plays_a_whole_battle():
    pytest.importorskip("lerobot")
    manager = make_agent(f"vla:{CHECKPOINT}")
    steps: list[SquadStep] = []
    manager.on_squad_action = steps.append
    battle = load_suite("val_v1").scenarios[0]
    client = LiveGameClient(server_url(), TICKS, write_oramap, message_timeout=150.0)
    started = time.monotonic()
    try:
        summary = play_battle(
            BattleEnv(client, 500, RewardWeights()), battle, manager, CommandsCodec(), seed=1
        )
        rejected = list(client.rejected)
    finally:
        client.close()
    seconds = time.monotonic() - started
    print(
        f"{battle.name}: {summary.outcome} in {summary.steps} steps, {seconds / max(len(steps), 1):.2f} s per decision"
    )
    assert summary.outcome in ("win", "lose", "draw")
    assert rejected == [] and summary.invalid_actions == 0 and manager.dropped == []
    assert steps and all(isinstance(step.action, SquadAction) for step in steps)
