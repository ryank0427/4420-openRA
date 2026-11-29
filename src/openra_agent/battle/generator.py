"""
generates a variety of battle situations for training based on configured options
"""

import math
import random
from dataclasses import dataclass, field
from fractions import Fraction

from openra_agent.battle.scenario import MAX_SQUAD_SIZE, Cell, EnemyControl, Scenario, UnitSpec, parse_control
from openra_agent.battle.terrain import TerrainOptions, generate_terrain
from openra_agent.battle.units import COSTS, army_cost
from openra_agent.squads.objectives import Objective, ObjectiveKind

Range = tuple[int, int]  # (min, max) inclusive
BALANCE_TRIES = 10_000  # enemy armies drawn before balancing gives up
CLEARANCE = 3  # min distance between an army's edge and a piece of terrain
_RANGES = ("own_count", "enemy_count", "width", "height", "separation")


@dataclass(frozen=True)
class GeneratorOptions:
    own_count: Range = (3, 3)
    enemy_count: Range = (3, 3)
    width: Range = (32, 40)
    height: Range = (26, 32)
    separation: Range = (16, 24)  # distance between center of opposing armies
    spread: int = 3  # every unit is within this many cells of its army's center
    margin: int = 3  # every unit is at least this many cells from the map's edge
    roster: dict[str, float] = field(
        default_factory=lambda: {"e1": 4, "e3": 2, "e2": 1, "e4": 1, "1tnk": 1, "2tnk": 1, "jeep": 1}
    )  # unit type: probability to be chosen
    balance: float | None = None  # max percent difference of enemy army cost compared to friendly army cost
    enemy_control: EnemyControl | str = EnemyControl.HUNT
    fog: bool = False
    mirror: bool = False  # the enemy's types are ours, in order (repeated if it has more units)
    terrain: TerrainOptions = field(default_factory=TerrainOptions)
    objective_hint: int | None = None

    def __post_init__(self) -> None:
        for name in _RANGES:
            value = getattr(self, name)
            if isinstance(value, list):
                object.__setattr__(self, name, tuple(value))
        if isinstance(self.roster, dict):
            object.__setattr__(self, "roster", dict(self.roster))
        found = _problems(self)
        if found:
            raise ValueError("bad generator options:\n- " + "\n- ".join(found))


def generate(seed: int, options: GeneratorOptions | None = None) -> Scenario:
    options = options or GeneratorOptions()
    name = f"gen_{seed}"
    rng = random.Random(seed)
    width, height = _pick(rng, options.width), _pick(rng, options.height)
    own_types = rng.choices(
        list(options.roster), list(options.roster.values()), k=_pick(rng, options.own_count)
    )
    enemy_types = _draw_enemy(rng, own_types, _pick(rng, options.enemy_count), options)
    if options.balance is not None:
        enemy_types = _balance(rng, name, own_types, enemy_types, options)
    own_centre, enemy_centre = _centers(rng, width, height, options)
    to_enemy = (enemy_centre[0] - own_centre[0], enemy_centre[1] - own_centre[1])
    own_facing = facing_towards(*to_enemy)
    own = _place(rng, own_types, own_centre, own_facing, options.spread)
    enemy = _place(rng, enemy_types, enemy_centre, (own_facing + 512) % 1024, options.spread)
    control, bot = _control(options.enemy_control)
    clear = disc(options.spread + CLEARANCE)
    try:
        terrain = generate_terrain(
            rng,
            width,
            height,
            options.terrain,
            keep_clear=[(cx + dx, cy + dy) for cx, cy in (own_centre, enemy_centre) for dx, dy in clear],
            connect=[own_centre, enemy_centre],
        )
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error
    objectives = (
        () if options.objective_hint is None else (_objective(rng, enemy_centre, width, height, options),)
    )
    return Scenario(
        name, width, height, own, enemy, control, options.fog, terrain.trees, terrain.water, bot, objectives
    )


def balanced(own_cost: int, enemy_cost: int, balance: float) -> bool:
    return abs(enemy_cost - own_cost) <= _fraction(balance) * own_cost


def facing_towards(dx: float, dy: float) -> int:
    return round(math.atan2(-dx, -dy) / (2 * math.pi) * 1024) % 1024


def disc(spread: int) -> list[Cell]:
    return [
        (dx, dy)
        for dx in range(-spread, spread + 1)
        for dy in range(-spread, spread + 1)
        if dx * dx + dy * dy <= spread * spread
    ]


def separations(box_x: int, box_y: int, separation: Range) -> dict[int, list[Cell]]:
    low, high = separation
    rings: dict[int, list[Cell]] = {}
    for dx in range(-box_x, box_x + 1):
        for dy in range(-box_y, box_y + 1):
            squared = dx * dx + dy * dy
            if low * low <= squared <= high * high:
                ring = (math.isqrt(4 * squared) + 1) // 2  # the distance, rounded half up
                rings.setdefault(ring, []).append((dx, dy))
    return rings


def _pick(rng: random.Random, value: Range) -> int:
    low, high = value
    return low if low == high else rng.randint(low, high)


def _fraction(value: float) -> Fraction:
    return Fraction(str(value))


def _control(choice: EnemyControl | str) -> tuple[EnemyControl, str | None]:
    return (choice, None) if isinstance(choice, EnemyControl) else parse_control(choice)


def _draw_enemy(rng: random.Random, own_types: list[str], count: int, options: GeneratorOptions) -> list[str]:
    if options.mirror:
        return [own_types[index % len(own_types)] for index in range(count)]
    return rng.choices(list(options.roster), list(options.roster.values()), k=count)


def _balance(
    rng: random.Random, name: str, own_types: list[str], enemy_types: list[str], options: GeneratorOptions
) -> list[str]:
    balance = options.balance
    own_cost = army_cost(own_types)
    if balanced(own_cost, army_cost(enemy_types), balance):
        return enemy_types
    low, high = options.enemy_count
    counts = range(low, high + 1)
    percent = f"{balance * 100:g}%"
    if options.mirror:
        possible = {army_cost(_draw_enemy(rng, own_types, count, options)) for count in counts}
    else:
        possible = set().union(*(_possible_costs(options.roster, count) for count in counts))
    closest = min(possible, key=lambda cost: (abs(cost - own_cost), cost))
    if not balanced(own_cost, closest, balance):
        gap = closest - own_cost
        units = _units(low) if low == high else f"{low}-{high} units"
        raise ValueError(
            f"{name}: can't balance the armies: ours ({_units(len(own_types))}) costs {own_cost}, and the closest "
            f"the enemy's {units} can cost is {closest}, {abs(gap)} {'more' if gap > 0 else 'less'}, beyond "
            f"balance {balance} ({percent} of ours is {float(_fraction(balance) * own_cost):g})"
        )
    for _ in range(BALANCE_TRIES - 1):  # the first draw was the first try
        enemy_types = _draw_enemy(rng, own_types, _pick(rng, options.enemy_count), options)
        if balanced(own_cost, army_cost(enemy_types), balance):
            return enemy_types
    raise ValueError(
        f"{name}: no enemy army within {percent} of ours (cost {own_cost}) in {BALANCE_TRIES} draws; one exists, "
        "but the roster's weights make it too unlikely: widen balance or change the roster"
    )


def _units(count: int) -> str:
    return f"{count} unit{'' if count == 1 else 's'}"


def _possible_costs(roster: dict[str, float], count: int) -> set[int]:
    costs = {COSTS[t] for t in roster}
    totals = {0}
    for _ in range(count):
        totals = {total + cost for total in totals for cost in costs}
    return totals


def _center_box(width: int, height: int, options: GeneratorOptions) -> tuple[int, int, int, int]:
    inset = options.margin + options.spread
    return inset, width - 1 - inset, inset, height - 1 - inset


def _centers(rng: random.Random, width: int, height: int, options: GeneratorOptions) -> tuple[Cell, Cell]:
    low_x, high_x, low_y, high_y = _center_box(width, height, options)
    rings = separations(high_x - low_x, high_y - low_y, options.separation)
    dx, dy = rng.choice(rings[rng.choice(sorted(rings))])
    x = rng.randint(max(low_x, low_x - dx), min(high_x, high_x - dx))
    y = rng.randint(max(low_y, low_y - dy), min(high_y, high_y - dy))
    return (x, y), (x + dx, y + dy)


def _objective(
    rng: random.Random, center: Cell, width: int, height: int, options: GeneratorOptions
) -> Objective:
    # objective location helps begin battles quicker when starting in fog
    assert options.objective_hint is not None
    dx, dy = rng.choice(disc(options.objective_hint))
    x = min(max(center[0] + dx, 1), width - 2)
    y = min(max(center[1] + dy, 1), height - 2)
    return Objective(ObjectiveKind.ATTACK, x, y)


def _place(rng: random.Random, types: list[str], center: Cell, facing: int, spread: int) -> list[UnitSpec]:
    cells = rng.sample(disc(spread), len(types))
    return [
        UnitSpec(t, center[0] + dx, center[1] + dy, facing) for t, (dx, dy) in zip(types, cells, strict=True)
    ]


def _problems(options: GeneratorOptions) -> list[str]:
    problems = _other_problems(options)
    shape = [name for name in _RANGES if not _is_range(getattr(options, name))]
    problems += [
        f"{name} must be a (min, max) pair of whole numbers, not {getattr(options, name)!r}" for name in shape
    ]
    if not _whole(options.spread) or options.spread < 0:
        problems.append(f"spread: {options.spread!r} must be a whole number, at least 0")
        shape.append("spread")
    if not _whole(options.margin) or options.margin < 1:
        problems.append(
            f"margin: {options.margin!r} must be a whole number, at least 1: 0 puts units on the 1-cell border "
            "outside the playable area"
        )
        shape.append("margin")
    if shape:
        return problems
    for name in _RANGES:
        low, high = getattr(options, name)
        if low > high:
            problems.append(f"{name}: the minimum {low} is above the maximum {high}")
    room = len(disc(options.spread))
    for name in ("own_count", "enemy_count"):
        low, high = getattr(options, name)
        if low < 1:
            problems.append(f"{name}: each side needs at least 1 unit, not {low}")
        if high > room:
            problems.append(
                f"{name}: {high} units don't fit on the {room} cells within spread {options.spread}"
            )
        if high > MAX_SQUAD_SIZE:
            problems.append(
                f"{name}: {high} units is more than one squad holds ({MAX_SQUAD_SIZE}); every unit is in squad 0 "
                "until the generator makes squads"
            )
    if options.separation[0] <= 2 * options.spread:
        problems.append(
            f"separation: the minimum {options.separation[0]} must be above twice the spread "
            f"({2 * options.spread}), so the two sides never share cells"
        )
    smallest = 2 * (options.margin + options.spread) + 1
    for name in ("width", "height"):
        if getattr(options, name)[0] < smallest:
            problems.append(
                f"{name}: the minimum {getattr(options, name)[0]} is below {smallest}, "
                f"too small for margin {options.margin} and spread {options.spread}"
            )
    if not problems:
        low_x, high_x, low_y, high_y = _center_box(options.width[0], options.height[0], options)
        if not separations(high_x - low_x, high_y - low_y, options.separation):
            problems.append(
                f"separation: no two sides {options.separation[0]}-{options.separation[1]} cells apart fit on the "
                f"smallest map, {options.width[0]}x{options.height[0]}, with margin {options.margin} and "
                f"spread {options.spread}"
            )
    return problems


def _other_problems(options: GeneratorOptions) -> list[str]:
    problems = []
    roster = options.roster
    if not isinstance(roster, dict) or not roster:
        problems.append(f"roster: {roster!r} must map at least one unit type to its weight")
    else:
        unknown = [t for t in roster if t not in COSTS]
        if unknown:
            problems.append(
                f"roster: unknown unit types {', '.join(map(repr, unknown))} (known: battle/units.py COSTS)"
            )
        not_positive = [t for t, weight in roster.items() if not (_number(weight) and weight > 0)]
        if not_positive:
            problems.append(
                f"roster: weights must be numbers above 0, not for {', '.join(map(repr, not_positive))}"
            )
    balance = options.balance
    if balance is not None and not (_number(balance) and math.isfinite(balance) and balance >= 0):
        problems.append(f"balance: {balance!r} must be None or a number at least 0")
    control = options.enemy_control
    if control is EnemyControl.BOT:
        problems.append("enemy_control: a bot needs its type: write bot:<type>, e.g. bot:normal")
    elif not isinstance(control, EnemyControl):
        try:
            parse_control(control)
        except ValueError as error:
            problems.append(f"enemy_control: {error}")
    for name in ("fog", "mirror"):
        if not isinstance(getattr(options, name), bool):
            problems.append(f"{name}: {getattr(options, name)!r} must be true or false")
    hint = options.objective_hint
    if hint is not None and not (_whole(hint) and hint >= 0):
        problems.append(f"objective_hint: {hint!r} must be None or a whole number of cells, at least 0")
    if not isinstance(options.terrain, TerrainOptions):
        problems.append(f"terrain: {options.terrain!r} must be a TerrainOptions")
    return problems


def _is_range(value: object) -> bool:
    return isinstance(value, tuple) and len(value) == 2 and all(_whole(v) for v in value)


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
