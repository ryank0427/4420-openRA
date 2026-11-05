"""
not built yet
tracks which units are a part of which squads
"""

from openra_agent.core.types import Observation


class SquadTracker:
    def update(self, state: Observation) -> None:
        raise NotImplementedError("Not built yet")

    def squads(self) -> list[int]:
        raise NotImplementedError("Not built yet")

    def own_slots(self, squad: int) -> tuple[int | None, ...]:
        """returns actor id of each squad member, None for empty positions in squad"""
        raise NotImplementedError("Not built yet")

    def enemy_slots(self, squad: int) -> tuple[int | None, ...]:
        """returns actor id of each squad member, None for empty positions in squad"""
        raise NotImplementedError("Not built yet")
