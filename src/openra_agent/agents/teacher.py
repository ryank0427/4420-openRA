"""
chooses an action prioritizing 1->4
1. pull back a badly hurt unit under fire (off by default: tuning found it lost more battles than it saved)
2. focus fire: every unit attacks one enemy; orders stand a few steps after it slips out of sight
3. chase: move towards the closest remembered enemy position when none are in sight
4. search: move to the objective's position if exists, then move from waypoint to waypoint, squad performs a grid search
"""

import math
import random
import zlib
from dataclasses import dataclass

from openra_agent.battle.rewards import unit_cost
from openra_agent.battle.scenario import Scenario
from openra_agent.core.interfaces import Agent, LayerAction, Memory
from openra_agent.core.types import Observation, Unit
from openra_agent.squads.action import ALL_UNITS, LabelledAction, SquadAction, SquadVerb, to_cell, to_fraction
from openra_agent.squads.observation import SquadObservation
from openra_agent.squads.tracker import FORGET_AFTER, known_dead

Cell = tuple[int, int]
Point = tuple[float, float]

HURT = 0.0  # pulls back units below this hp % - any amount above 0 decreased win rate
PULL_BACK = 4  # how far a unit pulls back when hurt
LINGER = 3  # waits in place this many steps when enemy leaves sight before chasing
# - fixed focus fire starting and stopping repeatedly on fog edge
REGROUP = (
    4  # while searching, the squad's units moves towards their center when more than this many tiles apart
)
# - fixed squad being spread out and picked off 1 by 1 after finding enemy during search
ARRIVED = 3  # distance from squad center to search location to be considered at location
CHECKED = 2  # distance from enemies last remembered location before deciding it has left
STALLED = (
    2  # steps until a unit decides it cannot get closer to a target, fixed units getting stuck on terrain
)
WAYPOINTS = (1 / 6, 1 / 2, 5 / 6)  # fractions used to make waypoints for grid search

NO_OP = SquadAction()
MOVING = (SquadVerb.MOVE, SquadVerb.ATTACK_MOVE)
FOCUS_RULES = ("value", "hp", "nearest")  # how the unit targeted by a focused fire is chosen
ENGAGE_RULES = ("attack", "attack_move")  # how the squad attacks an enemy
"""
engage added as potential fix for losing scenarios where the squad failed to effectively handle a jeep circling them
setting engage to attack_move allowed the squad to take out the jeeps but performed slightly worse overall,
instead losing in other scenarios where focusing fire would have been more successful
"""


@dataclass(frozen=True)
class TeacherSettings:
    hurt: float = HURT
    pull_back: int = PULL_BACK
    arrived: int = ARRIVED
    checked: int = CHECKED
    stalled: int = STALLED
    waypoints: tuple[float, ...] = WAYPOINTS
    focus: str = "value"
    engage: str = "attack"
    linger: int = LINGER
    regroup: int = REGROUP

    def __post_init__(self) -> None:
        found = []
        if not (_number(self.hurt) and 0 <= self.hurt <= 1):
            found.append(f"hurt {self.hurt!r} must be a share of health, 0 to 1")
        for name in ("pull_back", "arrived", "checked", "stalled", "linger", "regroup"):
            value = getattr(self, name)
            if not (isinstance(value, int) and not isinstance(value, bool) and value >= 0):
                found.append(f"{name} {value!r} must be a whole number, at least 0")
        if not (self.waypoints and all(_number(f) and 0 <= f <= 1 for f in self.waypoints)):
            found.append(f"waypoints {self.waypoints!r} must be fractions of the playable area, 0 to 1")
        if self.engage not in ENGAGE_RULES:
            found.append(f"engage {self.engage!r} must be one of: {', '.join(ENGAGE_RULES)}")
        if self.focus not in FOCUS_RULES:
            found.append(f"focus {self.focus!r} must be one of: {', '.join(FOCUS_RULES)}")
        if found:
            raise ValueError("bad teacher settings:\n- " + "\n- ".join(found))


@dataclass(frozen=True)
class SeenEnemy:
    unit: Unit
    step: int  # step this enemy unit was last seen


class TeacherMemory(Memory):
    def __init__(self, settings: TeacherSettings | None = None, forget_after: int = FORGET_AFTER) -> None:
        self.settings = settings or TeacherSettings()
        self.forget_after = forget_after
        self.step = 0
        self.enemies: dict[int, SeenEnemy] = {}
        self.focus: int | None = None  # the enemy fire is being focused on
        self.destination: Cell | None = None  # where the squad is moving
        self.visited: set[Cell] = set()  # search points visited
        self.pulled_back: set[int] = set()  # hurt units that have pulled back, avoids endless retreat
        self.hurt: set[int] = set()  # our units that lost health since the last step
        self.order: SquadAction | None = None  # the last squad-wide order, None to send the next one anyway
        self.sent_step = 0  # step the last order was sent
        self.rally: Cell | None = None  # where the squad is regrouping, None when it isn't
        self._hp: dict[int, float] = {}
        self._last: Observation | None = None

    def update(self, observation: Observation) -> None:
        self.step += 1
        before, self._last = self._last, observation
        for enemy in observation.enemy_units:
            self.enemies[enemy.actor_id] = SeenEnemy(enemy, self.step)
        dead = known_dead(before, observation)
        for actor_id, seen in list(self.enemies.items()):
            if actor_id in dead or self.step - seen.step >= self.forget_after:
                del self.enemies[actor_id]
        own = {unit.actor_id: unit.hp for unit in observation.own_units}
        self.hurt = {actor_id for actor_id, hp in own.items() if hp < self._hp.get(actor_id, hp)}
        self._hp = own
        self.pulled_back &= set(own)

    def remembered(self) -> list[SeenEnemy]:
        unseen = [seen for seen in self.enemies.values() if seen.step < self.step]
        return sorted(unseen, key=lambda seen: (-seen.step, seen.unit.actor_id))

    def forget(self, actor_id: int) -> None:
        self.enemies.pop(actor_id, None)


class Teacher(Agent):
    """
    standing_labels: when it plays NO_OP while a squad order stands, the label is that order, since a VLA can't see
    which order stands; play the labels through SquadManager(skip_repeats=True) so standing orders aren't re-sent
    """

    def __init__(
        self,
        noise: float = 0.0,
        seed: int = 0,
        settings: TeacherSettings | None = None,
        standing_labels: bool = True,
    ) -> None:
        if not (isinstance(noise, int | float) and not isinstance(noise, bool) and 0 <= noise <= 1):
            raise ValueError(f"noise must be a share of steps, 0 to 1, not {noise!r}")
        self.noise = noise
        self.seed = seed
        self.settings = settings or TeacherSettings()
        self.standing_labels = standing_labels
        self.rng = random.Random(seed)

    def start_battle(self, scenario: Scenario) -> None:
        self.rng = random.Random(zlib.crc32(f"{self.seed}/{scenario.name}".encode()))

    def make_memory(self) -> TeacherMemory:
        return TeacherMemory(self.settings)

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        if not isinstance(memory, TeacherMemory):
            raise TypeError(
                f"Teacher needs the TeacherMemory its make_memory gave, not {type(memory).__name__}"
            )
        if not isinstance(state, SquadObservation):
            raise TypeError(
                f"Teacher plays one squad's SquadObservation, not {type(state).__name__}: wrap it in SquadManager"
            )
        clean = decide(state, memory)
        label = clean
        has_units = any(unit is not None for unit in state.own_slots)
        if self.standing_labels and clean == NO_OP and memory.order is not None and has_units:
            label = memory.order
        if self.noise > 0 and self.rng.random() < self.noise:
            memory.order = None
            return LabelledAction(random_action(self.rng, state), label)
        return clean if label is clean else LabelledAction(clean, label)


class LabelPlayer(Agent):
    """imitates another agent by playing its labels"""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent

    def reset(self) -> None:
        self.agent.reset()

    def start_battle(self, scenario: Scenario) -> None:
        self.agent.start_battle(scenario)

    def make_memory(self) -> Memory:
        return self.agent.make_memory()

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        chosen = self.agent.act(state, memory)
        return chosen.label if isinstance(chosen, LabelledAction) else chosen


def decide(state: SquadObservation, memory: TeacherMemory) -> SquadAction:
    members = [(slot, unit) for slot, unit in enumerate(state.own_slots) if unit is not None]
    if not members:
        return NO_OP
    center = _centre([unit for _, unit in members])
    visible = [(slot, enemy) for slot, enemy in enumerate(state.enemy_slots) if enemy is not None]
    for _, unit in members:
        if unit.hp >= memory.settings.hurt:
            memory.pulled_back.discard(unit.actor_id)
    if visible:
        pull = _pull_back(state, memory, members, [enemy for _, enemy in visible], center)
        return pull if pull is not None else _focus_fire(state, memory, members, visible, center)
    memory.pulled_back.clear()
    if _lingering(memory, members):
        return NO_OP
    memory.focus = None
    if state.enemy_units:
        nearest = min(state.enemy_units, key=lambda e: (_distance2(center, _cell(e)), e.actor_id))
        return _attack_move(state, memory, members, _cell(nearest))
    chase = _chase(memory, members, center)
    if chase is not None:
        return _attack_move(state, memory, members, chase)
    rally = _rally_point(state, memory, members, center)
    if rally is not None:
        return _attack_move(state, memory, members, rally)
    return _attack_move(state, memory, members, _search_point(state, memory, members, center))


def random_action(rng: random.Random, state: SquadObservation) -> SquadAction:
    units = [slot for slot, unit in enumerate(state.own_slots) if unit is not None]
    targets = [
        slot
        for slot in range(len(state.enemy_slots))
        if state.enemy_slots[slot] is not None or state.remembered[slot] is not None
    ]
    verbs = [SquadVerb.NO_OP, SquadVerb.MOVE, SquadVerb.ATTACK_MOVE, SquadVerb.STOP]
    verb = rng.choice([*verbs, SquadVerb.ATTACK] if targets else verbs)
    unit = rng.choice([ALL_UNITS, *units])
    if verb is SquadVerb.ATTACK:
        return SquadAction(verb, unit, target=rng.choice(targets))
    if verb in MOVING:
        return SquadAction(verb, unit, x=rng.random(), y=rng.random())
    return SquadAction(verb, unit)


def _pull_back(
    state: SquadObservation,
    memory: TeacherMemory,
    members: list[tuple[int, Unit]],
    enemies: list[Unit],
    center: Point,
) -> SquadAction | None:
    for slot, unit in members:
        if (
            unit.hp >= memory.settings.hurt
            or unit.actor_id not in memory.hurt
            or unit.actor_id in memory.pulled_back
        ):
            continue
        enemy = min(enemies, key=lambda e: (_distance2(_cell(unit), _cell(e)), e.actor_id))
        cell = _retreat_cell(state, unit, enemy, center, memory.settings.pull_back)
        if cell is None:
            continue
        memory.pulled_back.add(unit.actor_id)
        return _move_to(state, SquadVerb.MOVE, slot, cell)  # one unit: the squad's order stands
    return None


def _retreat_cell(
    state: SquadObservation, unit: Unit, enemy: Unit, center: Point, distance: int
) -> Cell | None:
    """the cell a unit retreats towards: opposite direction of nearest enemy and towards squad center"""
    away = _unit_vector(unit.cell_x - enemy.cell_x, unit.cell_y - enemy.cell_y)
    if away is None:
        return None
    inward = _unit_vector(center[0] - unit.cell_x, center[1] - unit.cell_y) or (0.0, 0.0)
    direction = _unit_vector(away[0] + inward[0] / 2, away[1] + inward[1] / 2) or away
    cell = _inside(
        state, (round(unit.cell_x + distance * direction[0]), round(unit.cell_y + distance * direction[1]))
    )
    further = _distance2(cell, _cell(enemy)) > (math.dist(_cell(unit), _cell(enemy)) + 1) ** 2
    return cell if further else None


def _focus_fire(
    state: SquadObservation,
    memory: TeacherMemory,
    members: list[tuple[int, Unit]],
    visible: list[tuple[int, Unit]],
    center: Point,
) -> SquadAction:
    in_range = [
        (slot, enemy)
        for slot, enemy in visible
        if any(_distance2(_cell(unit), _cell(enemy)) <= unit.attack_range**2 for _, unit in members)
    ]
    current = next(((slot, enemy) for slot, enemy in visible if enemy.actor_id == memory.focus), None)
    if current is None or not (current in in_range or not in_range):
        if in_range and memory.settings.focus != "nearest":
            current = min(in_range, key=lambda se: (_focus_score(memory.settings.focus, se[1]), se[0]))
        else:
            current = min(visible, key=lambda se: (_distance2(center, _cell(se[1])), se[0]))
    changed = current[1].actor_id != memory.focus
    memory.focus = current[1].actor_id
    memory.destination = None
    resting = memory.pulled_back & memory.hurt
    idle = any(unit.is_idle and unit.actor_id not in resting for _, unit in members)
    if memory.settings.engage == "attack_move":
        if not (changed or idle) and memory.order is not None and memory.order.verb is SquadVerb.ATTACK_MOVE:
            return NO_OP
        action = _move_to(state, SquadVerb.ATTACK_MOVE, ALL_UNITS, _cell(current[1]))
        memory.order, memory.sent_step = action, memory.step
        return action
    return _send(memory, SquadAction(SquadVerb.ATTACK, ALL_UNITS, target=current[0]), resend=idle)


def _lingering(memory: TeacherMemory, members: list[tuple[int, Unit]]) -> bool:
    seen = memory.enemies.get(memory.focus) if memory.focus is not None else None
    recent = seen is not None and memory.step - seen.step <= memory.settings.linger
    return recent and not all(unit.is_idle for _, unit in members)


def _rally_point(
    state: SquadObservation, memory: TeacherMemory, members: list[tuple[int, Unit]], center: Point
) -> Cell | None:
    limit = memory.settings.regroup
    if not limit or len(members) < 2:
        memory.rally = None
        return None
    spread = max(math.dist(_cell(unit), center) for _, unit in members)
    if memory.rally is not None and (spread <= limit / 2 or _stalled(memory, members)):
        memory.rally = None
    elif memory.rally is None and spread > limit:
        memory.rally = _inside(state, (round(center[0]), round(center[1])))
    return memory.rally


def _chase(memory: TeacherMemory, members: list[tuple[int, Unit]], center: Point) -> Cell | None:
    """last known location of an enemy that retreated out of sight"""
    for seen in memory.remembered():
        cell = _cell(seen.unit)
        if _distance2(center, cell) <= memory.settings.checked**2 or (
            cell == memory.destination and _stalled(memory, members)
        ):
            memory.forget(seen.unit.actor_id)
            continue
        return cell
    return None


def _search_point(
    state: SquadObservation, memory: TeacherMemory, members: list[tuple[int, Unit]], center: Point
) -> Cell:
    objective = state.objective
    target = _inside(state, (objective.x, objective.y)) if objective.has_position else None
    grid = [
        (to_cell(fx, state.map_width), to_cell(fy, state.map_height))
        for fy in memory.settings.waypoints
        for fx in memory.settings.waypoints
    ]
    for point in (target, *grid):
        if point is not None and _distance2(center, point) <= memory.settings.arrived**2:
            memory.visited.add(point)
    if memory.destination is not None and _stalled(memory, members):
        memory.visited.add(memory.destination)
    if target is not None and target not in memory.visited:
        return target
    left = [point for point in grid if point not in memory.visited]
    if not left:  # searched everywhere: start the round again
        memory.visited -= set(grid)
        left = grid
    return min(left, key=lambda point: (_distance2(center, point), point))


def _attack_move(
    state: SquadObservation, memory: TeacherMemory, members: list[tuple[int, Unit]], cell: Cell
) -> SquadAction:
    memory.destination = cell
    action = _move_to(state, SquadVerb.ATTACK_MOVE, ALL_UNITS, cell)
    arrived = memory.settings.arrived
    short = any(unit.is_idle and _distance2(_cell(unit), cell) > arrived**2 for _, unit in members)
    return _send(memory, action, resend=short)


def _send(memory: TeacherMemory, action: SquadAction, resend: bool) -> SquadAction:
    if action == memory.order:
        return action if resend else NO_OP
    memory.order = action
    memory.sent_step = memory.step
    return action


def _move_to(state: SquadObservation, verb: SquadVerb, unit: int, cell: Cell) -> SquadAction:
    return SquadAction(
        verb, unit, x=to_fraction(cell[0], state.map_width), y=to_fraction(cell[1], state.map_height)
    )


def _stalled(memory: TeacherMemory, members: list[tuple[int, Unit]]) -> bool:
    moving = memory.order is not None and memory.order.verb in MOVING
    waited = memory.step - memory.sent_step >= memory.settings.stalled
    return moving and waited and all(unit.is_idle for _, unit in members)


def _focus_score(rule: str, enemy: Unit) -> float:
    return enemy.hp * unit_cost(enemy.type) if rule == "value" else enemy.hp


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _cell(unit: Unit) -> Cell:
    return unit.cell_x, unit.cell_y


def _centre(units: list[Unit]) -> Point:
    return sum(u.cell_x for u in units) / len(units), sum(u.cell_y for u in units) / len(units)


def _distance2(a: Point, b: Point) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _unit_vector(dx: float, dy: float) -> Point | None:
    length = math.hypot(dx, dy)
    return (dx / length, dy / length) if length > 1e-9 else None


def _inside(state: Observation, cell: tuple[int | None, int | None]) -> Cell:
    x, y = cell
    assert x is not None and y is not None
    return min(max(x, 1), state.map_width - 2), min(max(y, 1), state.map_height - 2)
