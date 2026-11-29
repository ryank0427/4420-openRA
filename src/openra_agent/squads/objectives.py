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
OBJECTIVE_VERSION = 1  # change if the instruction texts change

# (kind, has a position) -> instruction text
INSTRUCTIONS = {
    (ObjectiveKind.ATTACK, True): "Attack the enemy at the objective marker.",
    (ObjectiveKind.ATTACK, False): "Find and attack the enemy.",
    (ObjectiveKind.DEFEND, True): "Hold the objective marker against the enemy.",
    (ObjectiveKind.DEFEND, False): "Hold your position against the enemy.",
    (ObjectiveKind.SCOUT, True): "Scout the area around the objective marker, avoiding fights.",
    (ObjectiveKind.SCOUT, False): "Scout the map, avoiding fights.",
    (ObjectiveKind.REGROUP, True): "Regroup at the objective marker.",
    (ObjectiveKind.REGROUP, False): "Regroup around the squad's center.",
    (ObjectiveKind.RETREAT, True): "Retreat to the objective marker, avoiding fights.",
    (ObjectiveKind.RETREAT, False): "Retreat away from the enemy, avoiding fights.",
}


def instruction_text(objective: Objective) -> str:
    """the plain-text instruction a VLA reads for an objective"""
    if not isinstance(objective, Objective):
        raise TypeError(f"instruction_text needs an Objective, not {objective!r}")
    key = (objective.kind, objective.has_position)
    if key not in INSTRUCTIONS:
        raise ValueError(f"no instruction for objective kind {objective.kind!r}")
    return INSTRUCTIONS[key]
