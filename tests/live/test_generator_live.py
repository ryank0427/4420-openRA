"""Step 3.5 on the real server: generated battles start where they were generated and play to an end."""

import pytest
from support import TICKS, TIMEOUT, server_url

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.generator import GeneratorOptions, generate
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import EnemyControl
from openra_agent.battle.terrain import TerrainOptions
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.live_client import LiveGameClient

pytestmark = pytest.mark.live

MAX_STEPS = 300
OPTIONS = {
    "default": GeneratorOptions(),
    "balance": GeneratorOptions(own_count=(2, 5), enemy_count=(2, 5), balance=0.1),
    "mirror": GeneratorOptions(own_count=(2, 4), enemy_count=(2, 5), mirror=True),
    "hold": GeneratorOptions(enemy_control="hold"),
    "fog and hold": GeneratorOptions(fog=True, enemy_control="hold"),
    "bot": GeneratorOptions(enemy_control="bot:normal"),
    "terrain": GeneratorOptions(
        terrain=TerrainOptions(rivers=(1, 1), lakes=(1, 3), forests=(1, 3), trees=(2, 6))
    ),
}


def placed(units) -> list[tuple[str, int, int]]:
    return sorted((u.type, u.cell_x, u.cell_y) for u in units)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("label", list(OPTIONS))
def test_a_generated_battle_starts_as_generated_and_ends(label, seed):
    scenario = generate(seed, OPTIONS[label])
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
    assert placed(first.own_units) == sorted((s.type, s.x, s.y) for s in scenario.own)
    if scenario.enemy_control is EnemyControl.HOLD and not scenario.fog:
        assert placed(first.enemy_units) == sorted((s.type, s.x, s.y) for s in scenario.enemy)
    elif not scenario.fog:
        # a hunting or bot enemy may already have taken a step by the first observation
        assert sorted(u.type for u in first.enemy_units) == sorted(s.type for s in scenario.enemy)
        for unit in first.enemy_units:
            assert any(
                s.type == unit.type and max(abs(s.x - unit.cell_x), abs(s.y - unit.cell_y)) <= 2
                for s in scenario.enemy
            ), unit
    assert summary.outcome in ("win", "lose", "draw") and summary.invalid_actions == 0, summary
