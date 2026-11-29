"""
instruction sent from Captain agent to squad agent
"""

from dataclasses import dataclass
from enum import Enum


class ObjectiveKind(Enum):
    ATTACK = "attack"
    DEFEND = "defend"
    SCOUT = "scout"
    REGROUP = "regroup"
    RETREAT = "retreat"


@dataclass(frozen=True)
class Objective:
    kind: ObjectiveKind
    x: int | None = None
    y: int | None = None

    @property
    def has_position(self) -> bool:
        return self.x is not None and self.y is not None


DEFAULT_OBJECTIVE = Objective(ObjectiveKind.ATTACK)


def instruction_text(objective: Objective) -> str:
    raise NotImplementedError("Not built yet")
