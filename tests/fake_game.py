"""A fake game behind the `GameClient` protocol, for tests only: nothing in the package uses it.

It lets CI test code that needs a game to react to its orders, with no server and no Docker. A plumbing test, not a
simulator: an open grid of cells, units with hp, range and sight, hunt and hold enemies, fog, a result, and the cost of units killed on each side. Units move one cell at a time (diagonals allowed) and may share cells. Nothing here is tuned
to match Red Alert, and no result from it says anything about real play.
"""

import math
from dataclasses import dataclass
from enum import Enum

from openra_agent.battle.scenario import EnemyControl, Scenario
from openra_agent.battle.units import COSTS
from openra_agent.core.types import Command, Observation, Result, Unit, Verb

MAX_TICKS_PER_STEP = 5000  # the server's FastAdvance limit


class Side(Enum):
    OWN = "own"
    ENEMY = "enemy"


@dataclass(frozen=True)
class UnitStats:
    hp: int
    attack_range: float  # cells
    damage: int
    cooldown: int  # ticks between shots
    move_ticks: int  # ticks per cell moved
    sight: float  # cells


STATS = {
    "e1": UnitStats(hp=50, attack_range=5, damage=8, cooldown=15, move_ticks=8, sight=7),
    "e3": UnitStats(hp=45, attack_range=6, damage=15, cooldown=25, move_ticks=9, sight=7),
    "1tnk": UnitStats(hp=230, attack_range=5, damage=25, cooldown=20, move_ticks=4, sight=7),
}
DEFAULT_STATS = STATS["e1"]


@dataclass
class _Unit:
    actor_id: int
    side: Side
    type: str
    stats: UnitStats
    x: int
    y: int
    hp: int
    verb: Verb = Verb.STOP  # the current order: STOP (idle), MOVE, ATTACK_MOVE or ATTACK
    target_id: int | None = None
    target_x: int = 0
    target_y: int = 0
    cooldown: int = 0
    moved_ticks: int = 0

    def distance(self, other: "_Unit") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


class FakeGame:
    """Implements `GameClient`. `rejected` lists every command the game refused, for tests to inspect."""

    def __init__(self, ticks_per_step: int = 10) -> None:
        if not 1 <= ticks_per_step <= MAX_TICKS_PER_STEP:
            raise ValueError(f"ticks_per_step must be 1-{MAX_TICKS_PER_STEP}, got {ticks_per_step}")
        self.ticks_per_step = ticks_per_step
        self._units: dict[int, _Unit] = {}
        self._scenario: Scenario | None = None
        self._tick = 0
        self._result: Result | None = None
        self._closed = False
        self.rejected: list[Command] = []
        # like the server's military stats: credits killed and lost, which fog doesn't hide
        self._kills_cost = 0
        self._deaths_cost = 0

    def reset(self, scenario: Scenario, seed: int | None = None) -> Observation:
        """the fake game has no randomness, so the seed changes nothing: every battle replays the same"""
        self._check_open()
        _validate(scenario)
        self._scenario = scenario
        self._tick = 0
        self._result = None
        self.rejected = []
        self._units = {}
        self._kills_cost = self._deaths_cost = 0
        sides = [(Side.OWN, spec) for spec in scenario.own] + [(Side.ENEMY, spec) for spec in scenario.enemy]
        for actor_id, (side, spec) in enumerate(sides, start=1):
            stats = STATS.get(spec.type, DEFAULT_STATS)
            self._units[actor_id] = _Unit(actor_id, side, spec.type, stats, spec.x, spec.y, stats.hp)
        return self._observe()

    def step(self, commands: list[Command]) -> Observation:
        self._check_open()
        if self._scenario is None:
            raise RuntimeError("step() before reset()")
        if self._result is None:
            for command in commands:
                self._apply(command)
            for _ in range(self.ticks_per_step):
                self._advance()
                if self._result is not None:
                    break
        return self._observe()

    def close(self) -> None:
        self._closed = True

    # Commands

    def _apply(self, command: Command) -> None:
        unit = self._units.get(command.actor_id) if command.actor_id is not None else None
        if command.verb is Verb.NO_OP:
            return
        if unit is None or unit.side is not Side.OWN:  # orders are accepted only for our own actors
            self.rejected.append(command)
        elif command.verb is Verb.STOP:
            unit.verb, unit.target_id = Verb.STOP, None
        elif command.verb in (Verb.MOVE, Verb.ATTACK_MOVE) and self._in_bounds(
            command.target_x, command.target_y
        ):
            unit.verb, unit.target_id = command.verb, None
            unit.target_x, unit.target_y = command.target_x, command.target_y
        elif command.verb is Verb.ATTACK and command.target_actor_id in self._units:
            unit.verb, unit.target_id = Verb.ATTACK, command.target_actor_id
        else:  # an unsupported verb, a target off the map, or a dead or unknown target
            self.rejected.append(command)

    def _in_bounds(self, x: int | None, y: int | None) -> bool:
        assert self._scenario is not None
        return (
            x is not None
            and y is not None
            and 0 <= x < self._scenario.width
            and 0 <= y < self._scenario.height
        )

    # Simulation

    def _advance(self) -> None:
        assert self._scenario is not None
        self._tick += 1
        for unit in sorted(self._units.values(), key=lambda u: u.actor_id):
            if unit.actor_id not in self._units:  # killed earlier this tick
                continue
            unit.cooldown = max(0, unit.cooldown - 1)
            if unit.side is Side.ENEMY and self._scenario.enemy_control is EnemyControl.HUNT:
                self._hunt(unit)
            self._act(unit)
        self._check_result()

    def _hunt(self, unit: _Unit) -> None:
        if unit.verb is Verb.ATTACK and unit.target_id in self._units:
            return
        prey = self._nearest(unit, Side.OWN)
        if prey is not None:
            unit.verb, unit.target_id = Verb.ATTACK, prey.actor_id

    def _act(self, unit: _Unit) -> None:
        if unit.verb is Verb.ATTACK:
            target = self._units.get(unit.target_id) if unit.target_id is not None else None
            if target is None:
                unit.verb, unit.target_id = Verb.STOP, None
            elif unit.distance(target) <= unit.stats.attack_range:
                self._fire(unit, target)
            else:
                self._move_towards(unit, target.x, target.y)
        elif unit.verb is Verb.MOVE:
            self._move_towards(unit, unit.target_x, unit.target_y)
        elif unit.verb is Verb.ATTACK_MOVE:
            target = self._nearest(unit, _other(unit.side), within=unit.stats.attack_range)
            if target is not None:
                self._fire(unit, target)
            else:
                self._move_towards(unit, unit.target_x, unit.target_y)
        else:  # idle: fire at the nearest enemy in range
            target = self._nearest(unit, _other(unit.side), within=unit.stats.attack_range)
            if target is not None:
                self._fire(unit, target)

    def _fire(self, unit: _Unit, target: _Unit) -> None:
        if unit.cooldown > 0:
            return
        unit.cooldown = unit.stats.cooldown
        target.hp -= unit.stats.damage
        if target.hp <= 0:
            del self._units[target.actor_id]
            cost = COSTS.get(target.type, 0)
            if target.side is Side.ENEMY:
                self._kills_cost += cost
            else:
                self._deaths_cost += cost

    def _move_towards(self, unit: _Unit, x: int, y: int) -> None:
        if (unit.x, unit.y) == (x, y):
            if unit.verb in (Verb.MOVE, Verb.ATTACK_MOVE):
                unit.verb = Verb.STOP
            return
        unit.moved_ticks += 1
        if unit.moved_ticks >= unit.stats.move_ticks:
            unit.moved_ticks = 0
            unit.x += (x > unit.x) - (x < unit.x)
            unit.y += (y > unit.y) - (y < unit.y)

    def _nearest(self, unit: _Unit, side: Side, within: float = math.inf) -> _Unit | None:
        candidates = [u for u in self._units.values() if u.side is side and unit.distance(u) <= within]
        return min(candidates, key=lambda u: (unit.distance(u), u.actor_id), default=None)

    def _check_result(self) -> None:
        sides = {unit.side for unit in self._units.values()}
        if Side.OWN not in sides:  # also when both sides die in the same tick: our player has lost
            self._result = Result.LOSE
        elif Side.ENEMY not in sides:
            self._result = Result.WIN

    # Observation

    def _observe(self) -> Observation:
        assert self._scenario is not None
        own = [u for u in self._units.values() if u.side is Side.OWN]
        enemies = [u for u in self._units.values() if u.side is Side.ENEMY]
        if self._scenario.fog:
            enemies = [e for e in enemies if any(o.distance(e) <= o.stats.sight for o in own)]
        return Observation(
            tick=self._tick,
            map_width=self._scenario.width,
            map_height=self._scenario.height,
            own_units=tuple(_view(u) for u in sorted(own, key=lambda u: u.actor_id)),
            enemy_units=tuple(_view(u) for u in sorted(enemies, key=lambda u: u.actor_id)),
            done=self._result is not None,
            result=self._result,
            kills_cost=self._kills_cost,
            deaths_cost=self._deaths_cost,
        )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("the game is closed")


def _other(side: Side) -> Side:
    return Side.ENEMY if side is Side.OWN else Side.OWN


def _view(unit: _Unit) -> Unit:
    return Unit(
        actor_id=unit.actor_id,
        type=unit.type,
        cell_x=unit.x,
        cell_y=unit.y,
        hp=unit.hp / unit.stats.hp,
        attack_range=unit.stats.attack_range,
        is_idle=unit.verb is Verb.STOP,
    )


def _validate(scenario: Scenario) -> None:
    if not scenario.own or not scenario.enemy:
        raise ValueError(f"scenario {scenario.name!r}: each side needs at least one unit")
    for spec in (*scenario.own, *scenario.enemy):
        if not (0 <= spec.x < scenario.width and 0 <= spec.y < scenario.height):
            raise ValueError(f"scenario {scenario.name!r}: {spec} is off the map")
