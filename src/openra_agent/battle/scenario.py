"""
Battle starting state data structures
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


Cell = tuple[int, int]


class EnemyControl(Enum):
    """the names of enemy control agents"""

    HUNT = "hunt"
    HOLD = "hold"
    BOT = "bot"  # one of the openRA bots


# the names of each bot from openRA
BOTS = ("beginner", "easy", "medium", "rush", "normal", "turtle", "naval")
MAX_SQUADS = 6  # max number squads a user can have - may need to change
MAX_SQUAD_SIZE = 5  # max number of units in 1 squad - may need to change


@dataclass(frozen=True)
class UnitSpec:
    type: str  # unit name in openRA
    x: int
    y: int
    facing: int | None = None  # 0:north, 256:west, 512:south, 768:east, None: own faces east/enemy faces west
    squad: int = 0  # which of a players squad it is in


@dataclass(frozen=True)
class TreeSpec:
    type: str  # tree name in openRA, need to find all options later
    x: int
    y: int


@dataclass(frozen=True)
class Scenario:
    """Starting state of 1 battle"""

    name: str
    width: int
    height: int
    own: Iterable[UnitSpec] = ()
    enemy: Iterable[UnitSpec] = ()
    enemy_control: EnemyControl = (
        EnemyControl.HUNT
    )  # used for small scale battles where openRA bots don't work
    fog: bool = False
    trees: Iterable[TreeSpec] = ()
    water: Iterable[Cell] = ()  # all coordinates with water
    bot: str | None = None  # enemy control bot
    objective: str = ""  # objective given from captain agent

    def __post_init__(self) -> None:
        object.__setattr__(self, "own", tuple(self.own))
        object.__setattr__(self, "enemy", tuple(self.enemy))
        object.__setattr__(self, "trees", tuple(self.trees))
        object.__setattr__(self, "water", tuple(tuple(cell) for cell in self.water))


def control_text(control: EnemyControl, bot: str | None = None) -> str:
    return f"bot:{bot}" if control is EnemyControl.BOT else control.value


def parse_control(text: str) -> tuple[EnemyControl, str | None]:
    if isinstance(text, str) and text.startswith("bot:") and text[4:] in BOTS:
        return EnemyControl.BOT, text[4:]
    if text in (EnemyControl.HUNT.value, EnemyControl.HOLD.value):
        return EnemyControl(text), None
    raise ValueError(
        f"enemy control {text!r} must be hunt, hold or bot:<type>, with a type from {', '.join(BOTS)}"
    )
