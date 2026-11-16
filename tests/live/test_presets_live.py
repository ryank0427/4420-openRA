"""Step 3.3 on the real server: every shipped preset uploads as the battle it describes and plays to an end."""

import pytest
from support import TICKS, TIMEOUT, server_url

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.presets import load_preset, preset_names
from openra_agent.battle.rewards import RewardWeights
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.live_client import LiveGameClient

pytestmark = pytest.mark.live

MAX_STEPS = 300  # fog_search's holding enemy is out of sight, so AttackNearest draws it here


@pytest.mark.parametrize("name", preset_names())
def test_a_preset_plays_on_the_server_as_written(name):
    scenario = load_preset(name)
    client = LiveGameClient(server_url(), TICKS, write_oramap, message_timeout=TIMEOUT)
    starts = []
    try:
        env = BattleEnv(client, MAX_STEPS, TICKS, RewardWeights())
        summary = play_battle(
            env,
            scenario,
            AttackNearest(),
            CommandsCodec(),
            on_step=lambda step, before, commands, after: starts.append(before) if step == 1 else None,
        )
    finally:
        client.close()
    first = starts[0]
    assert (first.map_width, first.map_height) == (scenario.width, scenario.height)
    assert sorted(u.type for u in first.own_units) == sorted(spec.type for spec in scenario.own)
    if not scenario.fog:
        assert sorted(u.type for u in first.enemy_units) == sorted(spec.type for spec in scenario.enemy)
    assert summary.outcome in ("win", "lose", "draw") and summary.invalid_actions == 0, summary
