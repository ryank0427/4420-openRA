"""
Tracks which units are a part of which squads
"""
from openra_agent.battle.scenario import MAX_SQUADS, MAX_SQUAD_SIZE, Scenario
from openra_agent.core.types import Observation


class SquadTracker:
    def __init__(self, scenario: Scenario):
        self.scenario = scenario

        self._own_slots = {
            squad: [None] * MAX_SQUAD_SIZE
            for squad in range(MAX_SQUADS)
        }
            
        self._enemy_slots = {
            squad: [None] * MAX_SQUAD_SIZE
            for squad in range(MAX_SQUADS)
        }

    def update(self, state: Observation) -> None:
        # Assign starting friendly units to stable squad slots.
        if not any(any(slots) for slots in self._own_slots.values()):
            available = list(state.own_units)

            for spec in self.scenario.own:
                match = next(
                    (
                        unit 
                        for unit in available
                        if unit.type == spec.type
                        and unit.cell_x == spec.x
                        and unit.cell_y == spec.y
                    ),
                    None,
                )
                if match is not None:
                    slots = self._own_slots[spec.squad]
                    slot = slots.index(None)
                    slots[slot] = match.actor_id
                    available.remove(match)

        # Remove friendly units that are no longer alive
        alive = {unit.actor_id for unit in state.own_units}

        for slots in self._own_slots.values():
            for i, actor_id in enumerate(slots):
                if actor_id is not None and actor_id not in alive:
                    slots[i] = None

        # Track visible enemies for each squad
        for squad in self.squads():
            self._enemy_slots[squad] = [None] * MAX_SQUAD_SIZE

            squad_actor_ids = {
                actor_id
                for actor_id in self._own_slots[squad]
                if actor_id is not None
            }

            squad_units = [
                unit 
                for unit in state.own_units
                if unit.actor_id in squad_actor_ids
            ]

            if not squad_units:
                continue

            enemies = sorted(
                state.enemy_units,
                key=lambda enemy: min(
                    (enemy.cell_x - unit.cell_x) ** 2
                    + (enemy.cell_y - unit.cell_y) ** 2
                    for unit in squad_units
                ),
            )

            for i, enemy in enumerate(enemies[:MAX_SQUAD_SIZE]):
                self._enemy_slots[squad][i] = enemy.actor_id
    

    def squads(self) -> list[int]:
        return [
            squad 
            for squad in range(MAX_SQUADS)
            if any(unit.squad == squad for unit in self.scenario.own)
        ]

    def own_slots(self, squad: int) -> tuple[int | None, ...]:
        """Returns actor id of each squad member, None for empty positions in squad"""
        return tuple(self._own_slots[squad])

    def enemy_slots(self, squad: int) -> tuple[int | None, ...]:
        """Returns actor id of each tracked enemy, None for empty positions in squad"""
        return tuple(self._enemy_slots[squad])
