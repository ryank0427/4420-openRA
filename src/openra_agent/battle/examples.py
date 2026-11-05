"""
temp file for testing before battle generator is created
"""

import random

from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec

FIVE_UNITS = ("e1", "e1", "e1", "e3", "1tnk")
SMALL_BATTLE_TYPES = ("1tnk", "e1", "e3")


def small_battle(
    seed: int,
    own_units: int = 3,
    enemy_units: int = 3,
    width: int = 32,
    height: int = 24,
    fog: bool = False,
    enemy_control: EnemyControl = EnemyControl.HUNT,
) -> Scenario:
    rng = random.Random(seed)

    def group(count: int, centre_x: int) -> list[UnitSpec]:
        cells = [
            (x, y) for x in range(centre_x - 2, centre_x + 3) for y in range(height // 2 - 2, height // 2 + 3)
        ]
        return [UnitSpec(rng.choice(SMALL_BATTLE_TYPES), x, y) for x, y in rng.sample(cells, count)]

    own = group(own_units, width // 2 - 8)
    enemy = group(enemy_units, width // 2 + 8)
    return Scenario(f"small_{seed}", width, height, own, enemy, enemy_control, fog)



