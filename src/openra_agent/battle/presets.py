"""
fixed battles saved as .yaml files in configs/scenarios/, for putting an agent in a specific situation
every preset passes the validator when it loads
"""

from pathlib import Path

import yaml

from openra_agent.battle.scenario import Scenario, TreeSpec, UnitSpec, control_text, parse_control
from openra_agent.battle.validate import NAME_PATTERN, problems, validate
from openra_agent.core.config import CONFIG_DIR
from openra_agent.squads.objectives import Objective, ObjectiveKind

PRESETS_DIR = CONFIG_DIR / "scenarios"
SUFFIXES = (".yaml", ".yml")
REQUIRED_KEYS = ("width", "height", "own", "enemy")
OPTIONAL_KEYS = ("name", "description", "objectives", "enemy_control", "fog", "trees", "water")
UNIT_KEYS = ("type", "x", "y", "facing", "squad")  # facing and squad are optional
TREE_KEYS = ("type", "x", "y")
OBJECTIVE_KEYS = ("kind", "x", "y")  # x and y are optional, together
UNIT_EXAMPLE = "{type: e1, x: 3, y: 5}"
TREE_EXAMPLE = "{type: t01, x: 10, y: 8}"
OBJECTIVE_EXAMPLE = "{kind: attack, x: 30, y: 20}"


class PresetError(ValueError):
    """lists reasons a preset cannot be validated to be loaded"""

    def __init__(self, path: Path, problems: list[str]) -> None:
        self.path = path
        self.problems = problems
        super().__init__(f"bad preset {path}:\n- " + "\n- ".join(problems))


def preset_path(name_or_path: str | Path) -> Path:
    path = Path(name_or_path)
    if path.suffix in SUFFIXES:
        return path
    if not NAME_PATTERN.fullmatch(str(name_or_path)):
        raise ValueError(f"{str(name_or_path)!r} is not the name of a preset")
    return PRESETS_DIR / f"{name_or_path}.yaml"


def preset_names() -> list[str]:
    return sorted(path.stem for path in PRESETS_DIR.glob("*.yaml"))


def load_preset(name_or_path: str | Path) -> Scenario:
    path = preset_path(name_or_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"no preset {path} (presets in {PRESETS_DIR}: {', '.join(preset_names()) or 'none'})"
        )
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise PresetError(path, [f"it isn't valid YAML: {error}"]) from None
    return scenario_from_data(data, path)


def scenario_from_data(data: object, path: Path) -> Scenario:
    if not isinstance(data, dict):
        raise PresetError(path, ["it must hold a mapping of keys such as width, height, own and enemy"])

    found = [f"unknown key {key!r}" for key in data if key not in (*REQUIRED_KEYS, *OPTIONAL_KEYS)]
    found += [f"missing key {key!r}" for key in REQUIRED_KEYS if key not in data]
    if not isinstance(data.get("description", ""), str):
        found.append("description must be text")
    sides = {}
    for side in ("own", "enemy"):
        sides[side], side_problems = _units(side, data.get(side, []))
        found += side_problems
    trees, tree_problems = _trees(data.get("trees", []))
    water, water_problems = _water(data.get("water", []))
    objectives, objective_problems = _objectives(data.get("objectives", []))
    found += tree_problems + water_problems + objective_problems
    if found:
        raise PresetError(path, found)

    control, bot = data.get("enemy_control", "hunt"), None
    try:
        control, bot = parse_control(control)
    except ValueError:
        pass
    scenario = Scenario(
        name=data.get("name", path.stem),
        width=data["width"],
        height=data["height"],
        own=sides["own"],
        enemy=sides["enemy"],
        enemy_control=control,
        fog=data.get("fog", False),
        trees=trees,
        water=water,
        bot=bot,
        objectives=objectives,
    )
    found = problems(scenario)
    if found:
        raise PresetError(path, found)
    return scenario


def save_preset(
    scenario: Scenario, path: str | Path, description: str = "", *, overwrite: bool = False
) -> Path:
    validate(scenario)
    if not isinstance(description, str):
        raise TypeError(f"description must be text, not {description!r}")
    path = preset_path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass overwrite=True to replace it")
    data = preset_data(scenario, description)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, allow_unicode=True, width=100)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def preset_data(scenario: Scenario, description: str = "") -> dict:
    data: dict = {"name": scenario.name}
    if description:
        data["description"] = description
    data |= {
        "width": scenario.width,
        "height": scenario.height,
        "enemy_control": control_text(scenario.enemy_control, scenario.bot),
        "fog": scenario.fog,
        "own": [_unit_data(spec) for spec in scenario.own],
        "enemy": [_unit_data(spec) for spec in scenario.enemy],
    }
    if scenario.trees:
        data["trees"] = [{"type": tree.type, "x": tree.x, "y": tree.y} for tree in scenario.trees]
    if scenario.water:
        data["water"] = [list(cell) for cell in scenario.water]
    if scenario.objectives:
        data["objectives"] = [_objective_data(objective) for objective in scenario.objectives]
    return data


def _units(side: str, value: object) -> tuple[list[UnitSpec], list[str]]:
    if not isinstance(value, list):
        return [], [f"{side} must be a list of units such as {UNIT_EXAMPLE}"]
    units, found = [], []
    for index, unit in enumerate(value):
        where = f"{side}[{index}]"
        if not isinstance(unit, dict):
            found.append(f"{where} must be a unit such as {UNIT_EXAMPLE}, not {unit!r}")
            continue
        found += [f"{where}: unknown key {key!r}" for key in unit if key not in UNIT_KEYS]
        missing = [key for key in ("type", "x", "y") if key not in unit]
        found += [f"{where}: missing key {key!r}" for key in missing]
        if not missing:
            units.append(
                UnitSpec(unit["type"], unit["x"], unit["y"], unit.get("facing"), unit.get("squad", 0))
            )
    return units, found


def _trees(value: object) -> tuple[list[TreeSpec], list[str]]:
    if not isinstance(value, list):
        return [], [f"trees must be a list of trees such as {TREE_EXAMPLE}"]
    trees, found = [], []
    for index, tree in enumerate(value):
        where = f"trees[{index}]"
        if not isinstance(tree, dict):
            found.append(f"{where} must be a tree such as {TREE_EXAMPLE}, not {tree!r}")
            continue
        found += [f"{where}: unknown key {key!r}" for key in tree if key not in TREE_KEYS]
        missing = [key for key in TREE_KEYS if key not in tree]
        found += [f"{where}: missing key {key!r}" for key in missing]
        if not missing:
            trees.append(TreeSpec(tree["type"], tree["x"], tree["y"]))
    return trees, found


def _water(value: object) -> tuple[list[tuple], list[str]]:
    if not isinstance(value, list):
        return [], ["water must be a list of cells such as [17, 4]"]
    cells, found = [], []
    for index, cell in enumerate(value):
        if isinstance(cell, list) and len(cell) == 2:
            cells.append(tuple(cell))
        else:
            found.append(f"water[{index}] must be a cell such as [17, 4], not {cell!r}")
    return cells, found


def _objectives(value: object) -> tuple[list[Objective], list[str]]:
    if not isinstance(value, list):
        return [], [f"objectives must be a list of objectives, one per squad, such as {OBJECTIVE_EXAMPLE}"]
    objectives, found = [], []
    kinds = {kind.value: kind for kind in ObjectiveKind}
    for index, objective in enumerate(value):
        where = f"objectives[{index}]"
        if not isinstance(objective, dict):
            found.append(f"{where} must be an objective such as {OBJECTIVE_EXAMPLE}, not {objective!r}")
            continue
        found += [f"{where}: unknown key {key!r}" for key in objective if key not in OBJECTIVE_KEYS]
        if "kind" not in objective:
            found.append(f"{where}: missing key 'kind'")
        elif objective["kind"] not in kinds:
            found.append(f"{where}: kind {objective['kind']!r} must be one of: {', '.join(kinds)}")
        elif ("x" in objective) != ("y" in objective):
            found.append(f"{where}: give both x and y, or neither for an objective with no position")
        else:
            objectives.append(Objective(kinds[objective["kind"]], objective.get("x"), objective.get("y")))
    return objectives, found


def _objective_data(objective: Objective) -> dict:
    data: dict = {"kind": objective.kind.value}
    if objective.x is not None or objective.y is not None:
        data |= {"x": objective.x, "y": objective.y}
    return data


def _unit_data(spec: UnitSpec) -> dict:
    data = {"type": spec.type, "x": spec.x, "y": spec.y}
    if spec.facing is not None:
        data["facing"] = spec.facing
    if spec.squad:
        data["squad"] = spec.squad
    return data
