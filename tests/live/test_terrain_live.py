"""Step 3.4 on the real server: generated rivers, lakes and forests load, block the right cells and leave a path."""

import random

import pytest
from support import RawGame, play, spatial_at

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.battle.terrain import TerrainOptions, blocked_cells, generate_terrain
from openra_agent.core.interfaces import Memory
from openra_agent.core.types import Command, Verb

pytestmark = pytest.mark.live

PASSABILITY_CHANNEL = 3
WIDTH, HEIGHT = 36, 26
OWN, TARGET, ENEMY = (5, 13), (29, 13), (33, 2)  # the enemy sits in a corner, out of range of the walk
OPTIONS = TerrainOptions(rivers=(1, 1), lakes=(1, 2), forests=(1, 2), trees=(2, 4))
SEEDS = [1, 2, 3]


def around(cell, radius: int = 2):
    return [
        (cell[0] + dx, cell[1] + dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)
    ]


def walk_battle(seed: int) -> Scenario:
    terrain = generate_terrain(
        random.Random(seed),
        WIDTH,
        HEIGHT,
        OPTIONS,
        keep_clear=[*around(OWN), *around(TARGET), *around(ENEMY, 1)],
        connect=[OWN, TARGET],
    )
    return Scenario(
        f"walk_{seed}",
        WIDTH,
        HEIGHT,
        [UnitSpec("e1", *OWN)],
        [UnitSpec("e1", *ENEMY)],
        EnemyControl.HOLD,
        trees=terrain.trees,
        water=terrain.water,
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_generated_water_is_impassable_and_trees_arent_enemies(seed):
    scenario = walk_battle(seed)
    game = RawGame()
    try:
        game.reset(write_oramap(scenario), 1)
        observation = game.step().observation
        assert [enemy.type for enemy in observation.visible_enemies] == ["e1"]  # not the trees
        water = [spatial_at(observation, PASSABILITY_CHANNEL, *cell) for cell in scenario.water]
        dry = [spatial_at(observation, PASSABILITY_CHANNEL, *cell) for cell in around(OWN)]
    finally:
        game.close()
    assert set(water) == {0.0} and set(dry) == {1.0}


@pytest.mark.parametrize("seed", SEEDS)
def test_a_unit_walks_across_generated_terrain(seed):
    scenario = walk_battle(seed)
    blocked = set(scenario.water) | {cell for tree in scenario.trees for cell in blocked_cells(tree)}
    with play(write_oramap(scenario)) as client:
        rifle = client.first.own_units[0]
        cells = [(rifle.cell_x, rifle.cell_y)]
        observation = client.step(
            [Command(Verb.MOVE, rifle.actor_id, target_x=TARGET[0], target_y=TARGET[1])], 10
        )
        for _ in range(300):
            unit = observation.own_units[0]
            cells.append((unit.cell_x, unit.cell_y))
            if cells[-1] == TARGET:
                break
            observation = client.step([], 10)
    assert not set(cells) & blocked, sorted(set(cells) & blocked)
    assert cells[-1] == TARGET, cells[-10:]


@pytest.mark.parametrize("seed", [4, 5])
def test_a_battle_on_generated_terrain_ends(seed):
    own_centre, enemy_centre = (7, 13), (28, 13)
    own = [UnitSpec("e1", 6, 12), UnitSpec("e1", 6, 14), UnitSpec("e3", 8, 13)]
    enemy = [UnitSpec("e1", 29, 12), UnitSpec("e1", 29, 14), UnitSpec("e3", 27, 13)]
    terrain = generate_terrain(
        random.Random(seed),
        WIDTH,
        HEIGHT,
        OPTIONS,
        keep_clear=[*around(own_centre, 3), *around(enemy_centre, 3)],
        connect=[own_centre, enemy_centre],
    )
    scenario = Scenario(
        f"terrain_{seed}",
        WIDTH,
        HEIGHT,
        own,
        enemy,
        EnemyControl.HUNT,
        trees=terrain.trees,
        water=terrain.water,
    )
    agent = AttackNearest()
    with play(write_oramap(scenario)) as client:
        observation = client.first
        for _ in range(1500):
            if observation.done:
                break
            observation = client.step(list(agent.act(observation, Memory()).commands), 10)
    assert observation.done and observation.result is not None, (observation.tick, len(observation.own_units))
