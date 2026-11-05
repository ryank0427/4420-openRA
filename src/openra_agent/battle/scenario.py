"""
Battle starting state data structures
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


class EnemyControl(Enum):
    """"""

    HUNT = "hunt"  # search for opposing units to attack
    HOLD = "hold"  # stay still and attack any opposing units in range
                   # beginner, easy, medium, normal, rush, and turtle enemy ai behavior are all defined in OpenRA
                   # saw reports of them being broken across many versions, not yet tested here


@dataclass(frozen=True)
class UnitSpec:

    type: str  # unit name in openRA
    x: int
    y: int
    facing: int | None = None  # 0:north, 256:west, 512:south, 768:east, None: own faces east/enemy faces west


@dataclass(frozen=True)
class Scenario:
    """Starting state of 1 battle"""

    name: str
    width: int
    height: int
    own: Iterable[UnitSpec] = ()
    enemy: Iterable[UnitSpec] = ()
    enemy_control: EnemyControl = EnemyControl.HUNT # more enemy control behaviors to be implemented
    fog: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "own", tuple(self.own))
        object.__setattr__(self, "enemy", tuple(self.enemy))
