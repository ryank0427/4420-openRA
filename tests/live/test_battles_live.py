"""Our map writer and client on the real server: a scenario really plays the way it says."""

import pytest
from support import RawGame, play, run, spatial_at

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import EnemyControl, Scenario, TreeSpec, UnitSpec
from openra_agent.battle.terrain import blocked_cells
from openra_agent.core.interfaces import Memory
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


def test_with_fog_the_enemys_start_stays_unexplored():
    scenario = Scenario(
        "spawn", 32, 24, [UnitSpec("e1", 5, 12)], [UnitSpec("e1", 26, 12)], EnemyControl.HOLD, fog=True
    )
    map_data = write_oramap(scenario)
    seen = set()
    for seed in range(1, 7):
        game = RawGame()
        try:
            game.reset(map_data, seed)
            observation = game.step().observation
            assert not observation.visible_enemies  # the unit itself stays hidden
            seen.add(spatial_at(observation, FOG_CHANNEL, 26, 12))
        finally:
            game.close()
    assert seen == {0.0}


PASSABILITY_CHANNEL = 3
WALL_X, GAP = 15, range(19, 22)  # a wall down column 15 of a 32x24 map, open at y 19-21
TARGET = (25, 5)


def walk_past_a_wall(scenario: Scenario, blocked: set[tuple[int, int]]) -> list[tuple[int, int]]:
    with play(write_oramap(scenario)) as client:
        rifle = client.first.own_units[0]
        assert len(client.first.enemy_units) == 1  # the trees, owned by Neutral, aren't enemies
        cells = [(rifle.cell_x, rifle.cell_y)]
        observation = client.step(
            [Command(Verb.MOVE, rifle.actor_id, target_x=TARGET[0], target_y=TARGET[1])], 10
        )
        for _ in range(200):
            unit = observation.own_units[0]
            cells.append((unit.cell_x, unit.cell_y))
            if cells[-1] == TARGET:
                break
            observation = client.step([], 10)
    assert not set(cells) & blocked, sorted(set(cells) & blocked)
    assert cells[-1] == TARGET, cells[-10:]  # it got past the wall
    assert {y for x, y in cells if x == WALL_X} <= set(GAP)  # through the gap, the only way across
    return cells


def test_units_walk_around_water():
    water = [(WALL_X, y) for y in range(1, 23) if y not in GAP]
    scenario = Scenario(
        "water_wall", 32, 24, [UnitSpec("e1", 5, 5)], [UnitSpec("e1", 28, 22)], EnemyControl.HOLD, water=water
    )
    walk_past_a_wall(scenario, set(water))


def test_units_walk_around_trees():
    trees = [TreeSpec("t08", WALL_X, y) for y in range(1, 23) if y not in GAP]  # t08 blocks only its own cell
    scenario = Scenario(
        "tree_wall", 32, 24, [UnitSpec("e1", 5, 5)], [UnitSpec("e1", 28, 22)], EnemyControl.HOLD, trees=trees
    )
    walk_past_a_wall(scenario, {cell for tree in trees for cell in blocked_cells(tree)})


def test_water_is_impassable_and_trees_are_missing_from_the_passability_channel():
    scenario = Scenario(
        "passability",
        32,
        24,
        [UnitSpec("e1", 5, 5)],
        [UnitSpec("e1", 28, 20)],
        EnemyControl.HOLD,
        trees=[TreeSpec("t08", 20, 10)],
        water=[(15, 5)],
    )
    game = RawGame()
    try:
        game.reset(write_oramap(scenario), 1)
        observation = game.step().observation
        passable = {
            cell: spatial_at(observation, PASSABILITY_CHANNEL, *cell)
            for cell in [(15, 5), (20, 10), (10, 10)]
        }
        assert [enemy.type for enemy in observation.visible_enemies] == ["e1"]  # not the tree
    finally:
        game.close()
    # water, a tree's blocked cell, clear ground
    assert passable == {(15, 5): 0.0, (20, 10): 1.0, (10, 10): 1.0}


def test_a_battle_with_terrain_still_ends():
    water = [(WALL_X, y) for y in range(1, 23) if y not in GAP]
    scenario = Scenario(
        "terrain_battle",
        32,
        24,
        [UnitSpec("e1", 5, 5), UnitSpec("e1", 5, 7), UnitSpec("e3", 6, 6)],
        [UnitSpec("e1", 26, 18), UnitSpec("e1", 26, 20), UnitSpec("e3", 27, 19)],
        EnemyControl.HUNT,
        trees=[TreeSpec("t01", 10, 3), TreeSpec("tc05", 20, 10)],
        water=water,
    )
    agent = AttackNearest()
    with play(write_oramap(scenario)) as client:
        observation = client.first
        for _ in range(1500):
            if observation.done:
                break
            observation = client.step(list(agent.act(observation, Memory()).commands), 10)
    assert observation.done and observation.result is not None, (observation.tick, len(observation.own_units))
