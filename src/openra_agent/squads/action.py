"""
not built yet
specific behavior for squad agents
"""

from dataclasses import dataclass
from enum import Enum

from openra_agent.core.interfaces import LayerAction
from openra_agent.core.types import Command, Observation

ALL_UNITS = -1


class SquadVerb(Enum):
    NO_OP = 0
    MOVE = 1
    ATTACK_MOVE = 2
    ATTACK = 3
    STOP = 4


@dataclass(frozen=True)
class SquadAction(LayerAction):
    verb: SquadVerb = SquadVerb.NO_OP
    unit: int = ALL_UNITS  # an own slot, or ALL_UNITS
    target: int = 0  # an enemy slot, for ATTACK
    x: float = 0.5
    y: float = 0.5


def encode(action: SquadAction) -> list[float]:
    raise NotImplementedError("Not built yet")


def decode(numbers: list[float]) -> SquadAction:
    raise NotImplementedError("Not built yet")


class SquadCodec:
    """converts `SquadAction` to `Command' using `core.interfaces.Codec`"""

    def to_commands(self, action: LayerAction, state: Observation) -> list[Command]:
        raise NotImplementedError("Not built yet")
