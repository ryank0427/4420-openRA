"""
a squad's view as 32 numbers in [-1, 1] for the VLA
    - own slots x (hp, x, y): 15
    - enemy slots x (hp, x, y): 15
    - empty slots are (0, 0, 0)
    - visible enemies have positive health values, remembered enemies have negative health values
    - the objective's position (x, y): 2, or the squad's center when it has none
"""

from openra_agent.battle.scenario import MAX_SQUAD_SIZE
from openra_agent.core.types import Unit
from openra_agent.squads.action import to_fraction
from openra_agent.squads.observation import SquadObservation
from openra_agent.squads.tracker import ENEMY_SLOTS

STATE_VERSION = 1  # change if layout changes
PER_UNIT = 3  # hp, x, y
OWN_START = 0
ENEMY_START = OWN_START + MAX_SQUAD_SIZE * PER_UNIT
OBJECTIVE_START = ENEMY_START + ENEMY_SLOTS * PER_UNIT
STATE_SIZE = OBJECTIVE_START + 2


def state_vector(view: SquadObservation) -> list[float]:
    if not isinstance(view, SquadObservation):
        raise TypeError(f"state_vector encodes a squad's SquadObservation, not {type(view).__name__}")
    numbers = [0.0] * STATE_SIZE
    for slot, unit in enumerate(view.own_slots[:MAX_SQUAD_SIZE]):
        if unit is not None:
            _put(numbers, OWN_START + slot * PER_UNIT, unit, view, unit.hp)
    for slot in range(min(ENEMY_SLOTS, len(view.enemy_slots))):
        seen = view.enemy_slots[slot]
        remembered = view.remembered[slot] if slot < len(view.remembered) else None
        if seen is not None:
            _put(numbers, ENEMY_START + slot * PER_UNIT, seen, view, seen.hp)
        elif remembered is not None:
            _put(numbers, ENEMY_START + slot * PER_UNIT, remembered.unit, view, -remembered.unit.hp)
    x, y = _objective_cell(view)
    numbers[OBJECTIVE_START] = _coordinate(x, view.map_width)
    numbers[OBJECTIVE_START + 1] = _coordinate(y, view.map_height)
    return numbers


def _put(numbers: list[float], start: int, unit: Unit, view: SquadObservation, hp: float) -> None:
    numbers[start] = max(-1.0, min(1.0, hp))
    numbers[start + 1] = _coordinate(unit.cell_x, view.map_width)
    numbers[start + 2] = _coordinate(unit.cell_y, view.map_height)


def _objective_cell(view: SquadObservation) -> tuple[float, float]:
    objective = view.objective
    if objective.has_position:
        return objective.x, objective.y
    units = view.own_units
    if not units:
        return (view.map_width - 1) / 2, (view.map_height - 1) / 2
    return sum(u.cell_x for u in units) / len(units), sum(u.cell_y for u in units) / len(units)


def _coordinate(cell: float, size: int) -> float:
    return 2 * to_fraction(cell, size) - 1  # to_fraction also takes a squad center between cells
