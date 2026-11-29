"""
which of our units is in which squad, and each squad's own and enemy slots
- tracking is meant to serve as a way to condense information to only what is necessary for a given squad
- ex: tracks enemies a squad is currently fighting but not enemies fighting a different squad on the opposite side of the map

if every squad is full and the maximum number of squads has been reached,
units are kept on reserve without orders until a unit dies to allow space for them on one of the squads squad
- theoretically limit should never or very rarely be reached, more of a failsafe

enemies related to what a squad is doing are tracked in enemy slots
- while a friendly unit can only be a part of 1 squad, enemy units can be tracked by multiple squads
- if multi-squad combat ends up being common in full scale gameplay, the number of enemy slots can be increased

Includes ability to split+reassign squads for use by captain agent
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from openra_agent.battle.rewards import unit_cost
from openra_agent.battle.scenario import MAX_SQUAD_SIZE, MAX_SQUADS, Scenario
from openra_agent.core.types import Observation, Unit

log = logging.getLogger(__name__)

ENEMY_SLOTS = 5  # number of enemies each squad tracks
FORGET_AFTER = (
    25  # non-killed enemy removed from slots after this many steps without appearing in an observation
)
# occurs when an enemy retreats into the fog

NewUnitRule = Callable[["SquadTracker", Unit], None]


class SquadFull(ValueError):
    """a squad has no free slot"""


@dataclass(frozen=True)
class _Enemy:
    unit: Unit
    last_seen: int  # the step it was last in sight


class SquadTracker:
    def __init__(self, scenario: Scenario | None = None, forget_after: int = FORGET_AFTER) -> None:
        if not (isinstance(forget_after, int) and not isinstance(forget_after, bool) and forget_after >= 1):
            raise ValueError(
                f"forget_after must be a whole number of steps, at least 1, not {forget_after!r}"
            )
        self.forget_after = forget_after
        self._planned = [spec.squad for spec in scenario.own] if scenario is not None else None
        self._planned_types = [spec.type for spec in scenario.own] if scenario is not None else None
        self._own: dict[int, list[int | None]] = {}  # squad -> own slots
        self._enemy: dict[int, list[int | None]] = {}  # squad -> enemy slots
        self._reserve: list[int] = []
        self._units: dict[int, Unit] = {}  # our units in the last observation
        self._enemies: dict[int, _Enemy] = {}  # every enemy seen and not forgotten
        self._next_squad = 0
        self._step = 0
        self._last: Observation | None = None

    def squads(self) -> list[int]:
        return sorted(self._own)

    def own_slots(self, squad: int) -> tuple[int | None, ...]:
        """the actor id in each of the squad's own slots, None for a free slot"""
        return tuple(self._slots(squad))

    def enemy_slots(self, squad: int) -> tuple[int | None, ...]:
        """the actor id of the enemy in each of the squad's enemy slots, None for a free slot"""
        self._slots(squad)
        return tuple(self._enemy[squad])

    def members(self, squad: int) -> list[int]:
        """the squad's units in slot order"""
        return [actor_id for actor_id in self._slots(squad) if actor_id is not None]

    def squad_of(self, actor_id: int) -> int | None:
        """the unit's squad, None if it's in the reserve or unknown"""
        for squad, slots in self._own.items():
            if actor_id in slots:
                return squad
        return None

    def reserve(self) -> tuple[int, ...]:
        return tuple(self._reserve)

    def unit(self, actor_id: int) -> Unit | None:
        """our unit as last observed"""
        return self._units.get(actor_id)

    def last_seen(self, actor_id: int) -> Unit | None:
        """an enemy as it was last seen, None once it's forgotten or known dead"""
        enemy = self._enemies.get(actor_id)
        return enemy.unit if enemy is not None else None

    def steps_unseen(self, actor_id: int) -> int | None:
        """steps since the enemy was last in sight: 0 while in sight, None when forgotten or killed"""
        enemy = self._enemies.get(actor_id)
        return self._step - enemy.last_seen if enemy is not None else None

    def centre(self, squad: int) -> tuple[int, int, int]:
        """the squad's centre as (sum of x, sum of y, members), so comparisons stay in whole numbers"""
        units = [self._units[actor_id] for actor_id in self.members(squad) if actor_id in self._units]
        return sum(u.cell_x for u in units), sum(u.cell_y for u in units), len(units)

    def distance2(self, squad: int, x: int, y: int) -> int:
        """the squared distance from the squad's centre to (x, y), times its member count squared"""
        sx, sy, n = self.centre(squad)
        return (n * x - sx) ** 2 + (n * y - sy) ** 2

    def new_squad(self) -> int:
        if len(self._own) >= MAX_SQUADS:
            raise ValueError(f"there are already {MAX_SQUADS} squads, the most a side may have")
        squad = self._next_squad
        self._next_squad += 1
        self._own[squad] = [None] * MAX_SQUAD_SIZE
        self._enemy[squad] = [None] * ENEMY_SLOTS
        return squad

    def add(self, actor_id: int, squad: int) -> int:
        if actor_id not in self._reserve:
            raise ValueError(f"unit {actor_id} isn't in the reserve: use move() for a unit in a squad")
        slot = self._free_slot(squad, preferred=None, joining=1)
        self._reserve.remove(actor_id)
        self._own[squad][slot] = actor_id
        return slot

    def move(self, actor_id: int, squad: int) -> int:
        """a unit changes squads"""
        old = self.squad_of(actor_id)
        if old is None:
            return self.add(actor_id, squad)
        if old == squad:
            return self._own[squad].index(actor_id)
        slot = self._free_slot(squad, preferred=self._own[old].index(actor_id), joining=1)
        self._own[old][self._own[old].index(actor_id)] = None
        self._own[squad][slot] = actor_id
        self._drop_if_empty(old)
        return slot

    def to_reserve(self, actor_id: int) -> None:
        squad = self.squad_of(actor_id)
        if squad is None:
            if actor_id not in self._reserve:
                raise ValueError(f"unit {actor_id} isn't one of our tracked units")
            return
        self._own[squad][self._own[squad].index(actor_id)] = None
        self._reserve.append(actor_id)
        self._drop_if_empty(squad)

    def split(self, squad: int, actor_ids: list[int]) -> int:
        """these units of the squad form a new squad, keeping their slot numbers; returns the new squad"""
        missing = [actor_id for actor_id in actor_ids if actor_id not in self._slots(squad)]
        if missing:
            raise ValueError(f"units {missing} aren't in squad {squad}")
        new = self.new_squad()
        for actor_id in actor_ids:
            slot = self._own[squad].index(actor_id)
            self._own[squad][slot] = None
            self._own[new][slot] = actor_id
        self._drop_if_empty(squad)
        return new

    def merge(self, into: int, other: int) -> None:
        moving = self.members(other)
        self._free_slot(into, preferred=None, joining=len(moving))  # raises SquadFull if they don't all fit
        for actor_id in moving:
            self.move(actor_id, into)

    def disband(self, squad: int) -> None:
        members = self.members(squad)
        self._reserve.extend(members)
        del self._own[squad]
        del self._enemy[squad]

    def update(self, state: Observation, place_new: NewUnitRule | None = None) -> list[int]:
        """
        removes dead units and adds new units from an observation
        """
        self._step += 1
        before, self._last = self._last, state
        self._units = {unit.actor_id: unit for unit in state.own_units}
        for squad in list(self._own):
            self._own[squad] = [a if a in self._units else None for a in self._own[squad]]
            self._drop_if_empty(squad)
        self._reserve = [a for a in self._reserve if a in self._units]
        known = {a for slots in self._own.values() for a in slots if a is not None} | set(self._reserve)
        new = [
            unit for unit in sorted(state.own_units, key=lambda u: u.actor_id) if unit.actor_id not in known
        ]
        if before is None and self._planned is not None:
            self._place_planned(new)
        else:
            for unit in new:
                self._reserve.append(unit.actor_id)
                if place_new is not None:
                    place_new(self, unit)
        self._follow_enemies(before, state)
        return [unit.actor_id for unit in new]

    def _place_planned(self, units: list[Unit]) -> None:
        planned, types = self._planned, self._planned_types
        assert planned is not None and types is not None
        if [u.type for u in units] != types:
            raise ValueError(
                f"the first observation's units {[u.type for u in units]}, in actor-id order, aren't the "
                f"scenario's {types}: can't tell which squad each is in"
            )
        squads = {squad: self.new_squad() for squad in sorted(set(planned))}
        for unit, squad in zip(units, planned, strict=True):
            self._reserve.append(unit.actor_id)
            self.add(unit.actor_id, squads[squad])

    def _follow_enemies(self, before: Observation | None, state: Observation) -> None:
        visible = {unit.actor_id: unit for unit in state.enemy_units}
        for actor_id, unit in visible.items():
            self._enemies[actor_id] = _Enemy(unit, self._step)
        dead = known_dead(before, state)
        gone = {
            actor_id
            for actor_id, enemy in self._enemies.items()
            if actor_id in dead or self._step - enemy.last_seen >= self.forget_after
        }
        for actor_id in gone:
            del self._enemies[actor_id]
        for squad in self._own:
            slots = [a if a in self._enemies else None for a in self._enemy[squad]]
            waiting = [u for a, u in visible.items() if a not in slots]
            waiting.sort(key=lambda u: (self.distance2(squad, u.cell_x, u.cell_y), u.actor_id))
            for unit in waiting:
                slot = self._enemy_slot_for_newcomer(slots, visible)
                if slot is None:
                    break
                slots[slot] = unit.actor_id
            self._enemy[squad] = slots

    def _enemy_slot_for_newcomer(self, slots: list[int | None], visible: dict[int, Unit]) -> int | None:
        if None in slots:
            return slots.index(None)
        unseen = [(self._enemies[a].last_seen, a, index) for index, a in enumerate(slots) if a not in visible]
        return min(unseen)[2] if unseen else None

    def _slots(self, squad: int) -> list[int | None]:
        if squad not in self._own:
            raise ValueError(f"there is no squad {squad}; the squads are {self.squads()}")
        return self._own[squad]

    def _free_slot(self, squad: int, preferred: int | None, joining: int) -> int:
        slots = self._slots(squad)
        free = [index for index, actor_id in enumerate(slots) if actor_id is None]
        if len(free) < joining:
            raise SquadFull(
                f"squad {squad} has {MAX_SQUAD_SIZE - len(free)} of {MAX_SQUAD_SIZE} units: no room for {joining} "
                "more; use another squad, split it, or keep the unit in the reserve"
            )
        return preferred if preferred is not None and slots[preferred] is None else free[0]

    def _drop_if_empty(self, squad: int) -> None:
        if squad in self._own and all(actor_id is None for actor_id in self._own[squad]):
            del self._own[squad]
            del self._enemy[squad]


def known_dead(before: Observation | None, state: Observation) -> set[int]:
    if before is None or before.kills_cost is None or state.kills_cost is None:
        return set()
    killed = state.kills_cost - before.kills_cost
    visible = {unit.actor_id for unit in state.enemy_units}
    vanished = [u for u in before.enemy_units if u.actor_id not in visible]
    if killed <= 0 or not vanished:
        return set()
    if sum(unit_cost(u.type) for u in vanished) == killed:
        return {u.actor_id for u in vanished}
    matches = [u for u in vanished if unit_cost(u.type) == killed]
    return {matches[0].actor_id} if len(matches) == 1 else set()


def join_nearest_squad(tracker: SquadTracker, unit: Unit) -> None:
    for squad in sorted(tracker.squads(), key=lambda s: (tracker.distance2(s, unit.cell_x, unit.cell_y), s)):
        try:
            tracker.add(unit.actor_id, squad)
            return
        except SquadFull:
            continue
    if len(tracker.squads()) < MAX_SQUADS:
        tracker.add(unit.actor_id, tracker.new_squad())
    else:
        log.info("unit %d stays in the reserve: all %d squads are full", unit.actor_id, MAX_SQUADS)
