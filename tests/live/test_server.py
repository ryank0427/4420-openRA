"""Live checks for roadmap step 4. Need a server started with TICKS_PER_STEP=10 at `server.url`:

uv run pytest tests/live --live
"""

import subprocess
import time

import pytest
from support import server_url

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.examples import small_battle
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.live_client import LiveGameClient
from openra_agent.core.runner import run_episode
from openra_agent.server.build import load_pins, patch_files

pytestmark = pytest.mark.live
TICKS = 10


@pytest.fixture
def client():
    game = LiveGameClient(server_url(), TICKS, write_oramap)
    yield game
    game.close()


def test_game_does_not_advance_between_calls(client):
    scenario = small_battle(11, enemy_control=EnemyControl.HOLD)
    first = client.reset(scenario)
    assert (first.map_width, first.map_height) == (scenario.width, scenario.height)  # our uploaded map
    assert len(first.own_units) == len(scenario.own)
    before = client.step([], TICKS)
    time.sleep(5)  # about 125 ticks at normal speed if the game were running
    after = client.step([], TICKS)
    assert after.tick - before.tick == TICKS
    assert [(u.cell_x, u.cell_y) for u in after.own_units] == [(u.cell_x, u.cell_y) for u in before.own_units]


def test_a_scripted_agent_plays_a_battle_on_an_uploaded_map(client):
    scenario = small_battle(12, own_units=3, enemy_units=3, enemy_control=EnemyControl.HUNT)
    summary = run_episode(
        client, scenario, AttackNearest(), CommandsCodec(), max_steps=600, ticks_per_step=TICKS
    )
    print(summary)
    assert summary.outcome in ("win", "lose"), summary
    assert summary.ticks <= (summary.steps + 1) * TICKS  # +1: the empty step inside reset


@pytest.mark.parametrize(
    ("outcome", "scenario"),
    [
        (
            "win",  # 3 tanks against 1 rifleman who holds still
            Scenario(
                "live_win",
                32,
                24,
                [UnitSpec("2tnk", 10 + i, 10) for i in range(3)],
                [UnitSpec("e1", 14, 12)],
                EnemyControl.HOLD,
            ),
        ),
        (
            "lose",  # 1 rifleman against 3 hunting tanks
            Scenario(
                "live_lose",
                32,
                24,
                [UnitSpec("e1", 10, 10)],
                [UnitSpec("2tnk", 14 + i, 12) for i in range(3)],
                EnemyControl.HUNT,
            ),
        ),
    ],
)
def test_a_decided_game_ends_with_the_right_result(client, outcome, scenario):
    summary = run_episode(
        client, scenario, AttackNearest(), CommandsCodec(), max_steps=300, ticks_per_step=TICKS
    )
    print(summary)
    assert summary.outcome == outcome, summary
    assert (summary.own_units_left == 0) == (outcome == "lose")
    assert (summary.enemy_units_seen_left == 0) == (outcome == "win")


def test_patches_apply_to_the_pinned_commit(tmp_path):
    pins = load_pins()
    git = ["git", "-c", "core.autocrlf=false", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "fetch", "-q", "--depth=1", pins.openra_rl_repo, pins.openra_rl_commit], check=True)
    subprocess.run([*git, "checkout", "-q", "FETCH_HEAD"], check=True)
    for patch in patch_files():  # one at a time, as the build does: later patches build on earlier ones
        subprocess.run([*git, "apply", str(patch)], check=True)
