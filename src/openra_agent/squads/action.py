"""
defines what a squad can do in one step
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from numbers import Real

from openra_agent.battle.scenario import MAX_SQUAD_SIZE
from openra_agent.core.interfaces import LayerAction
from openra_agent.core.types import Command, Observation, Verb
from openra_agent.squads.observation import SquadObservation
from openra_agent.squads.tracker import ENEMY_SLOTS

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
    unit: int = ALL_UNITS
    target: int = 0
    x: float = 0.5  # fractional coordinates on map
    y: float = 0.5


@dataclass(frozen=True)
class LabelledAction(LayerAction):
    action: SquadAction
    label: SquadAction


# to_cell and to_fraction allow commands to give relative locations on maps of various sizes, useful for search
def to_cell(fraction: float, size: int) -> int:
    return 1 + math.floor(fraction * max(size - 3, 0) + 0.5)  # halves round up, not to even


def to_fraction(cell: int, size: int) -> float:
    span = size - 3
    if span <= 0:
        return 0.5
    return min(1.0, max(0.0, (cell - 1) / span))


def action_problems(action: SquadAction) -> list[str]:
    found = []
    if not isinstance(action.verb, SquadVerb):
        found.append(f"verb {action.verb!r} must be a SquadVerb")
    if not (_whole(action.unit) and (action.unit == ALL_UNITS or 0 <= action.unit < MAX_SQUAD_SIZE)):
        found.append(
            f"unit {action.unit!r} must be ALL_UNITS ({ALL_UNITS}) or an own slot, 0-{MAX_SQUAD_SIZE - 1}"
        )
    if not (_whole(action.target) and 0 <= action.target < ENEMY_SLOTS):
        found.append(f"target {action.target!r} must be an enemy slot, 0-{ENEMY_SLOTS - 1}")
    for name in ("x", "y"):
        value = getattr(action, name)
        if not (_number(value) and math.isfinite(value) and 0 <= value <= 1):
            found.append(f"{name} {value!r} must be a number from 0 to 1")
    return found


VERBS = tuple(SquadVerb)
UNITS = (ALL_UNITS, *range(MAX_SQUAD_SIZE))
VERB_START = 0
UNIT_START = VERB_START + len(VERBS)
TARGET_START = UNIT_START + len(UNITS)
XY_START = TARGET_START + ENEMY_SLOTS
ACTION_SIZE = XY_START + 2  # 18
ACTION_VERSION = 1


def encode(action: SquadAction) -> list[float]:
    if not isinstance(action, SquadAction):
        raise TypeError(f"encode takes a SquadAction, not {type(action).__name__}")
    found = action_problems(action)
    if found:
        raise ValueError(f"bad SquadAction {action}:\n- " + "\n- ".join(found))
    numbers = [0.0] * ACTION_SIZE
    numbers[VERB_START + VERBS.index(action.verb)] = 1.0
    numbers[UNIT_START + UNITS.index(action.unit)] = 1.0
    numbers[TARGET_START + action.target] = 1.0
    numbers[XY_START] = 2 * action.x - 1
    numbers[XY_START + 1] = 2 * action.y - 1
    return numbers


def decode(numbers: Sequence[float]) -> SquadAction:
    if isinstance(numbers, str | bytes) or len(numbers) != ACTION_SIZE:
        raise ValueError(f"an action vector has {ACTION_SIZE} numbers, not {len(numbers)}")
    for index, value in enumerate(numbers):
        if not (isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)):
            raise ValueError(f"action vector number {index} is {value!r}, not a finite number")
    numbers = [float(value) for value in numbers]
    return SquadAction(
        VERBS[_largest(numbers[VERB_START:UNIT_START])],
        UNITS[_largest(numbers[UNIT_START:TARGET_START])],
        _largest(numbers[TARGET_START:XY_START]),
        _fraction(numbers[XY_START]),
        _fraction(numbers[XY_START + 1]),
    )


def same_action(first: SquadAction, second: SquadAction, tolerance: float = 1e-6) -> bool:
    return (
        (first.verb, first.unit, first.target) == (second.verb, second.unit, second.target)
        and abs(first.x - second.x) <= tolerance
        and abs(first.y - second.y) <= tolerance
    )


class SquadCodec:
    """
    turns a SquadAction into commands for the squad's units
    attacks on an enemy unit that retreated out of sight makes units move to the enemies last remembered location
        - fixes units getting distracted after an enemy retreats
    """

    def to_commands(self, action: LayerAction, state: Observation) -> list[Command]:
        if not isinstance(action, SquadAction):
            raise TypeError(f"SquadCodec converts a SquadAction, not {type(action).__name__}")
        if not isinstance(state, SquadObservation):
            raise TypeError(f"SquadCodec needs a squad's SquadObservation, not {type(state).__name__}")
        found = action_problems(action)
        if found:
            raise ValueError(f"bad SquadAction {action}:\n- " + "\n- ".join(found))
        if action.verb is SquadVerb.NO_OP:
            return []
        if action.unit == ALL_UNITS:
            actor_ids = [unit.actor_id for unit in state.own_slots if unit is not None]
        else:
            chosen = state.own_slots[action.unit] if action.unit < len(state.own_slots) else None
            actor_ids = [] if chosen is None else [chosen.actor_id]
        if action.verb is SquadVerb.STOP:
            return [Command(Verb.STOP, actor_id=actor_id) for actor_id in actor_ids]
        if action.verb in (SquadVerb.MOVE, SquadVerb.ATTACK_MOVE):
            verb = Verb.MOVE if action.verb is SquadVerb.MOVE else Verb.ATTACK_MOVE
            x, y = to_cell(action.x, state.map_width), to_cell(action.y, state.map_height)
            return [Command(verb, actor_id=actor_id, target_x=x, target_y=y) for actor_id in actor_ids]
        return self._attack(action.target, state, actor_ids)

    def _attack(self, target: int, state: SquadObservation, actor_ids: list[int]) -> list[Command]:
        seen = state.enemy_slots[target] if target < len(state.enemy_slots) else None
        if seen is not None:
            return [Command(Verb.ATTACK, actor_id=a, target_actor_id=seen.actor_id) for a in actor_ids]
        remembered = state.remembered[target] if target < len(state.remembered) else None
        if remembered is not None:
            x, y = remembered.unit.cell_x, remembered.unit.cell_y
            return [Command(Verb.ATTACK_MOVE, actor_id=a, target_x=x, target_y=y) for a in actor_ids]
        return []


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _largest(group: Sequence[float]) -> int:
    return max(range(len(group)), key=lambda index: (group[index], -index))


def _fraction(number: float) -> float:
    return min(1.0, max(0.0, (number + 1) / 2))
