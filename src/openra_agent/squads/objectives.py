"""
not built yet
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
    x: int
    y: int


def instruction_text(objective: Objective) -> str:
    raise NotImplementedError("Not built yet")
