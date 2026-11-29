"""
what one squad's agent sees each step
"""

from dataclasses import dataclass, field

from openra_agent.battle.terrain import Terrain
from openra_agent.core.types import Observation, Unit
from openra_agent.squads.objectives import DEFAULT_OBJECTIVE, Objective


@dataclass(frozen=True)
class RememberedEnemy:
    unit: Unit
    steps_ago: int


@dataclass(frozen=True)
class SquadObservation(Observation):
    squad: int = 0  # squad id from tracker
    own_slots: tuple[Unit | None, ...] = ()
    enemy_slots: tuple[Unit | None, ...] = ()
    remembered: tuple[RememberedEnemy | None, ...] = ()
    objective: Objective = DEFAULT_OBJECTIVE
    terrain: Terrain = field(default_factory=Terrain)
