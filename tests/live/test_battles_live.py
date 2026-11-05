"""Our map writer and client on the real server: a scenario really plays the way it says."""

import pytest
from support import RawGame, play, run, spatial_at

from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.core.types import Command, Verb

pytestmark = pytest.mark.live

FOG_CHANNEL = 4


def distance(observation) -> int:
    own, enemy = observation.own_units[0], observation.enemy_units[0]
    return max(abs(own.cell_x - enemy.cell_x), abs(own.cell_y - enemy.cell_y))


def duel(control: EnemyControl, fog: bool) -> bytes:
    return write_oramap(
        Scenario("duel", 32, 24, [UnitSpec("e1", 3, 3)], [UnitSpec("e1", 28, 20)], control, fog)
    )


def test_hunt_walks_towards_us():
    with play(duel(EnemyControl.HUNT, fog=False)) as client:
        distances = [distance(client.first)]
        for _ in range(8):
            distances.append(distance(run(client, 5)))
        assert distances == sorted(distances, reverse=True) and distances[-1] < distances[0] - 10


def test_hunt_finds_us_through_fog():
    with play(duel(EnemyControl.HUNT, fog=True)) as client:
        assert not client.first.enemy_units  # out of sight at first
        observation = run(client, 80)
        assert not observation.own_units or observation.own_units[0].hp < 1.0


def test_hold_stays_put():
    with play(duel(EnemyControl.HOLD, fog=False)) as client:
        start = [(unit.cell_x, unit.cell_y) for unit in client.first.enemy_units]
        after = run(client, 100)
        assert [(unit.cell_x, unit.cell_y) for unit in after.enemy_units] == start


def test_the_client_gives_hp_as_a_fraction_and_range_in_cells():
    scenario = Scenario(
        "conversions",
        32,
        24,
        [UnitSpec("2tnk", 5, 5)],
        [UnitSpec("e1", 8, 5), UnitSpec("e1", 25, 18)],
        EnemyControl.HOLD,
    )
    with play(write_oramap(scenario)) as client:
        rifle = client.first.enemy_units[1]
        assert rifle.attack_range == 5.0 and rifle.hp == 1.0  # undamaged, out of range
        tank = client.first.own_units[0]
        attack = Command(Verb.ATTACK, tank.actor_id, target_actor_id=rifle.actor_id)
        observation = run(client, 40, (attack,))
        assert 0.0 < observation.own_units[0].hp < 1.0  # the rifleman next to it has been firing


def test_with_fog_the_area_around_our_spawn_starts_explored_and_the_spawn_can_be_the_enemys():
    # Our slot gets a spawn point at random and the area round it starts explored, so with the map writer's spawn at the
    # enemy's centre the fog channel can give away where the enemy starts. Step 7's task 6 fixes this: see STEP_7_START.md.
    scenario = Scenario(
        "spawn", 32, 24, [UnitSpec("e1", 5, 12)], [UnitSpec("e1", 26, 12)], EnemyControl.HOLD, fog=True
    )
    map_data = write_oramap(scenario)
    seen = set()
    for seed in range(1, 7):  # four seeds were enough to see both, in two runs of each
        game = RawGame()
        try:
            game.reset(map_data, seed)
            observation = game.step().observation
            assert not observation.visible_enemies  # the unit itself stays hidden
            seen.add(spatial_at(observation, FOG_CHANNEL, 26, 12))
        finally:
            game.close()
    assert seen == {0.0, 0.5}
