"""
generates a mix of random battles for creating suites
the conditions of battles for a suite are generated based on the options set here
"""

from collections.abc import Iterator

from openra_agent.battle.generator import GeneratorOptions, generate
from openra_agent.battle.scenario import Scenario
from openra_agent.battle.terrain import TerrainOptions

EVAL_SEEDS = 100_000
VAL_SEEDS = 200_000
TUNE_SEEDS = 300_000
TRAINING_SEEDS = 1_000_000

COMBINATIONS = tuple((fog, control) for fog in (False, True) for control in ("hunt", "hold"))
TERRAIN_EVERY = 4  # every xth battle of a combination has terrain
LIGHT_TERRAIN = TerrainOptions(lakes=(0, 1), forests=(1, 2), trees=(2, 6))
OBJECTIVE_HINT = 3  # squad 0 attacks a cell within 3 cells of the enemy's starting center


def options(fog: bool, control: str, terrain: bool) -> GeneratorOptions:
    return GeneratorOptions(
        own_count=(2, 5),
        enemy_count=(2, 5),
        balance=0.3,
        enemy_control=control,
        fog=fog,
        terrain=LIGHT_TERRAIN if terrain else TerrainOptions(),
        objective_hint=OBJECTIVE_HINT,
    )


def mix(per_combination: int, first_seed: int) -> list[Scenario]:
    seeds = _seeds(first_seed)
    battles = []
    for fog, control in COMBINATIONS:
        for index in range(per_combination):
            choice = options(fog, control, terrain=index % TERRAIN_EVERY == TERRAIN_EVERY - 1)
            battles.append(_first_that_generates(seeds, choice))
    return battles


def _seeds(first: int) -> Iterator[int]:
    seed = first
    while True:
        yield seed
        seed += 1


def _first_that_generates(seeds: Iterator[int], choice: GeneratorOptions) -> Scenario:
    for seed in seeds:
        try:
            return generate(seed, choice)
        except ValueError:
            continue
    raise AssertionError("unreachable? - out of seeds")
