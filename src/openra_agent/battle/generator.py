"""
not built yet
generates a variety of battles for training based on configured options

"""

from dataclasses import dataclass, field

from openra_agent.battle.scenario import EnemyControl, Scenario


@dataclass(frozen=True)
class GeneratorOptions:
    """generated battles config"""

    # tuple[int, int] are all (min value, max value here)
    own_count: tuple[int, int] = (3, 3)
    enemy_count: tuple[int, int] = (3, 3)
    width: tuple[int, int] = (32, 40)
    height: tuple[int, int] = (26, 32)
    separation: tuple[int, int] = (16, 24)  # distance tp
    spread: int = 3  # how tightly grouped units begin
    margin: int = 3  # how close units can be to map border
    roster: dict[str, float] = field(
        default_factory=lambda: {"e1": 4, "e3": 2, "e2": 1, "e4": 1, "1tnk": 1, "2tnk": 1, "jeep": 1}
    )  # unit type -> how likely - currently probabilities were randomly picked
    balance: float | None = None  # distance allowed between friendly unit cost and enemy unit cost
    enemy_control: EnemyControl = EnemyControl.HUNT # type of agent controlling enemies
    fog: bool = False


def generate(seed: int, options: GeneratorOptions | None = None) -> Scenario:
    raise NotImplementedError("Not built yet")
