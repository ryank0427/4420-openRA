"""
checks if a Scenario has any values that would cause errors
lists all reasons an invalid map failed to validate
used by map writer before attempting to write map to server
"""

import re
from collections import Counter

from openra_agent.battle.scenario import (
    BOTS,
    MAX_SQUAD_SIZE,
    MAX_SQUADS,
    Cell,
    EnemyControl,
    Scenario,
    UnitSpec,
)
from openra_agent.battle.terrain import TREE_FOOTPRINTS, blocked_cells, footprint
from openra_agent.battle.units import UNIT_TYPES
from openra_agent.squads.objectives import Objective, ObjectiveKind

NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
# file names that cause errors for windows
WINDOWS_DEVICES = frozenset(
    ["con", "prn", "aux", "nul"] + [f"{port}{n}" for port in ("com", "lpt") for n in range(1, 10)]
)
SMALLEST_MAP = 3  # smallest possible, not smallest to have a reasonable battle


class ScenarioError(ValueError):
    def __init__(self, name: object, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(f"scenario {name!r} is invalid:\n- " + "\n- ".join(problems))


def validate(scenario: Scenario) -> None:
    found = problems(scenario)
    if found:
        raise ScenarioError(scenario.name, found)


def problems(scenario: Scenario) -> list[str]:
    """lists any reasons a scenario is not valid"""
    found = _name_problems(scenario.name)
    width, height = scenario.width, scenario.height
    sized = _whole(width) and _whole(height)
    if not sized:
        found.append(f"the map's size must be whole numbers, not {width!r}x{height!r}")
    elif width < SMALLEST_MAP or height < SMALLEST_MAP:
        sized = False
        found.append(f"the map is {width}x{height}; it must be at least {SMALLEST_MAP}x{SMALLEST_MAP}")
    control = scenario.enemy_control
    if not isinstance(control, EnemyControl):
        found.append(f"enemy_control {control!r} must be one of: hunt, hold, bot:<type>")
    elif control is EnemyControl.BOT and scenario.bot not in BOTS:
        found.append(f"a bot-controlled enemy needs a bot from {', '.join(BOTS)}, not {scenario.bot!r}")
    elif control is not EnemyControl.BOT and scenario.bot is not None:
        found.append(
            f"bot {scenario.bot!r} is set, but the enemy is controlled by {control.value}, must choose one or the other"
        )
    found += _objective_problems(scenario, (width, height) if sized else None)
    if not isinstance(scenario.fog, bool):
        found.append(f"fog must be true or false, not {scenario.fog!r}")

    cells: dict[Cell, list[str]] = {}
    for side, units in (("own", scenario.own), ("enemy", scenario.enemy)):
        if not units:
            found.append(f"each side needs at least one unit, and {side} has none")
        for index, spec in enumerate(units):
            label = _label(side, index, spec)
            if spec.type not in UNIT_TYPES:
                found.append(
                    f"{label}: unknown unit type {spec.type!r}, see UNIT_TYPES in battle/units.py for valid options"
                )
            if spec.facing is not None and not (_whole(spec.facing) and 0 <= spec.facing <= 1023):
                found.append(f"{label}: facing {spec.facing!r} must be 0-1023 or None")
            if not (_whole(spec.squad) and 0 <= spec.squad < MAX_SQUADS):
                found.append(f"{label}: squad {spec.squad!r} must be 0-{MAX_SQUADS - 1}")
            if not (_whole(spec.x) and _whole(spec.y)):
                found.append(f"{label}: its position must be whole numbers")
                continue
            if sized and not (1 <= spec.x <= width - 2 and 1 <= spec.y <= height - 2):
                found.append(
                    f"{label} is outside the bounds of the playable area, x 1-{width - 2} and y 1-{height - 2}"
                )
            cells.setdefault((spec.x, spec.y), []).append(label)
        sizes = Counter(spec.squad for spec in units if _whole(spec.squad) and 0 <= spec.squad < MAX_SQUADS)
        missing = [squad for squad in range(max(sizes, default=-1)) if squad not in sizes]
        if missing:
            found.append(
                f"{side} has squads {', '.join(map(str, sorted(sizes)))} but not {', '.join(map(str, missing))}: "
                "number a side's squads from 0 with no gaps"
            )
        for squad, size in sorted(sizes.items()):
            if size > MAX_SQUAD_SIZE:
                found.append(
                    f"{side} squad {squad} has {size} units, the maximum squad size is {MAX_SQUAD_SIZE}"
                )
    for (x, y), labels in cells.items():
        if len(labels) > 1:
            found.append(f"{' and '.join(labels)} are on the same cell, ({x},{y})")
    found += _terrain_problems(scenario, cells, (width, height) if sized else None)
    return found


def _terrain_problems(
    scenario: Scenario, units: dict[Cell, list[str]], size: tuple[int, int] | None
) -> list[str]:
    """water and trees must be inside map bounds and cannot overlap other terrain or units"""
    found = []

    def inside(x: int, y: int) -> bool:
        return size is None or (1 <= x <= size[0] - 2 and 1 <= y <= size[1] - 2)

    blocked: dict[Cell, str] = {}  # cell -> what blocks it
    for index, cell in enumerate(scenario.water):
        if not (len(cell) == 2 and _whole(cell[0]) and _whole(cell[1])):
            found.append(f"water[{index}] {cell!r} must be a cell, two whole numbers")
            continue
        if cell in blocked:
            found.append(f"water cell ({cell[0]},{cell[1]}) is listed twice")
            continue
        if not inside(*cell):
            found.append(f"water cell ({cell[0]},{cell[1]}) is outside the playable area")
        blocked[cell] = "water"
    for index, tree in enumerate(scenario.trees):
        label = f"trees[{index}] {tree.type} at ({tree.x},{tree.y})"
        if tree.type not in TREE_FOOTPRINTS:
            found.append(
                f"{label}: unknown tree type {tree.type!r} (known: battle/terrain.py TREE_FOOTPRINTS)"
            )
            continue
        if not (_whole(tree.x) and _whole(tree.y)):
            found.append(f"{label}: its position must be whole numbers")
            continue
        if not all(inside(*cell) for cell in footprint(tree)):
            found.append(f"{label}: its footprint reaches outside the playable area")
        for cell in blocked_cells(tree):
            if cell in blocked:
                found.append(f"{label} blocks ({cell[0]},{cell[1]}), which {blocked[cell]} already blocks")
            else:
                blocked[cell] = label
    for cell, labels in units.items():
        if cell in blocked:
            what = "is water" if blocked[cell] == "water" else f"is blocked by {blocked[cell]}"
            found += [f"{label} stands on a cell that {what}" for label in labels]
    return found


def _objective_problems(scenario: Scenario, size: tuple[int, int] | None) -> list[str]:
    objectives = tuple(scenario.objectives)
    if not objectives:
        return []
    found = []
    squads = {spec.squad for spec in scenario.own if _whole(spec.squad)}
    if len(objectives) != len(squads):
        found.append(
            f"there are {len(objectives)} objectives for {len(squads)} squads: give one per squad, in squad order, "
            "or none"
        )
    for index, objective in enumerate(objectives):
        label = f"objectives[{index}]"
        if not isinstance(objective, Objective):
            found.append(f"{label} {objective!r} must be an Objective")
            continue
        if not isinstance(objective.kind, ObjectiveKind):
            kinds = ", ".join(kind.value for kind in ObjectiveKind)
            found.append(f"{label}: kind {objective.kind!r} must be one of: {kinds}")
        x, y = objective.x, objective.y
        if x is None and y is None:
            continue
        if not (_whole(x) and _whole(y)):
            found.append(f"{label}: its position must be two whole numbers, or neither x nor y for none")
        elif size is not None and not (1 <= x <= size[0] - 2 and 1 <= y <= size[1] - 2):
            found.append(
                f"{label} at ({x},{y}) is outside the playable area, x 1-{size[0] - 2} and y 1-{size[1] - 2}"
            )
    return found


def _name_problems(name: object) -> list[str]:
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        return [f"{name!r} cannot be used for a file name"]
    if name.lower() in WINDOWS_DEVICES:
        return [f"{name!r} cannot be used for a file name on windows"]
    return []


def _label(side: str, index: int, spec: UnitSpec) -> str:
    return f"{side}[{index}] {spec.type} at ({spec.x},{spec.y})"


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
