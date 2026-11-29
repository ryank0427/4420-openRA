"""
converts battle data into json and back
"""

from openra_agent.battle.scenario import TreeSpec
from openra_agent.battle.terrain import Terrain
from openra_agent.core.interfaces import CommandsAction, LayerAction
from openra_agent.core.types import Command, Observation, Result, Unit, Verb
from openra_agent.squads.action import SquadAction, SquadVerb
from openra_agent.squads.objectives import Objective, ObjectiveKind
from openra_agent.squads.observation import RememberedEnemy, SquadObservation

UNIT_FIELDS = ("actor_id", "type", "cell_x", "cell_y", "hp", "attack_range", "is_idle")
GAME_FIELDS = ("tick", "map_width", "map_height", "done", "kills_cost", "deaths_cost", "server_reward")
COMMAND_FIELDS = ("actor_id", "target_actor_id", "target_x", "target_y", "item_type", "queued")


def unit_data(unit: Unit) -> dict:
    return {name: getattr(unit, name) for name in UNIT_FIELDS}


def unit_from(data: dict) -> Unit:
    return Unit(**{name: data[name] for name in UNIT_FIELDS})


def view_data(view: SquadObservation) -> dict:
    """everything but terrain, which is the same every step and saved once per battle"""
    return {
        **{name: getattr(view, name) for name in GAME_FIELDS},
        "result": view.result.value if view.result is not None else None,
        "own_units": [unit_data(unit) for unit in view.own_units],
        "enemy_units": [unit_data(unit) for unit in view.enemy_units],
        "squad": view.squad,
        "own_slots": [_maybe_unit(unit) for unit in view.own_slots],
        "enemy_slots": [_maybe_unit(unit) for unit in view.enemy_slots],
        "remembered": [
            None if seen is None else {"unit": unit_data(seen.unit), "steps_ago": seen.steps_ago}
            for seen in view.remembered
        ],
        "objective": objective_data(view.objective),
    }


def view_from(data: dict, terrain: Terrain) -> SquadObservation:
    return SquadObservation(
        **{name: data[name] for name in GAME_FIELDS},
        result=Result(data["result"]) if data["result"] is not None else None,
        own_units=tuple(unit_from(unit) for unit in data["own_units"]),
        enemy_units=tuple(unit_from(unit) for unit in data["enemy_units"]),
        squad=data["squad"],
        own_slots=tuple(None if unit is None else unit_from(unit) for unit in data["own_slots"]),
        enemy_slots=tuple(None if unit is None else unit_from(unit) for unit in data["enemy_slots"]),
        remembered=tuple(
            None if seen is None else RememberedEnemy(unit_from(seen["unit"]), seen["steps_ago"])
            for seen in data["remembered"]
        ),
        objective=objective_from(data["objective"]),
        terrain=terrain,
    )


def objective_data(objective: Objective) -> dict:
    return {"kind": objective.kind.value, "x": objective.x, "y": objective.y}


def objective_from(data: dict) -> Objective:
    return Objective(ObjectiveKind(data["kind"]), data["x"], data["y"])


def terrain_data(terrain: Terrain) -> dict:
    return {
        "trees": [{"type": tree.type, "x": tree.x, "y": tree.y} for tree in terrain.trees],
        "water": [list(cell) for cell in terrain.water],
    }


def terrain_from(data: dict) -> Terrain:
    return Terrain(
        tuple(TreeSpec(tree["type"], tree["x"], tree["y"]) for tree in data["trees"]),
        tuple((x, y) for x, y in data["water"]),
    )


def command_data(command: Command) -> dict:
    return {"verb": command.verb.value, **{name: getattr(command, name) for name in COMMAND_FIELDS}}


def command_from(data: dict) -> Command:
    return Command(Verb(data["verb"]), **{name: data[name] for name in COMMAND_FIELDS})


def action_data(action: LayerAction) -> dict:
    if isinstance(action, SquadAction):
        return {
            "kind": "squad",
            "verb": action.verb.name,
            "unit": action.unit,
            "target": action.target,
            "x": action.x,
            "y": action.y,
        }
    if isinstance(action, CommandsAction):
        return {"kind": "commands", "commands": [command_data(command) for command in action.commands]}
    raise TypeError(f"a recording holds SquadActions and CommandsActions, not {type(action).__name__}")


def action_from(data: dict) -> LayerAction:
    if data["kind"] == "squad":
        return SquadAction(SquadVerb[data["verb"]], data["unit"], data["target"], data["x"], data["y"])
    if data["kind"] == "commands":
        return CommandsAction(tuple(command_from(command) for command in data["commands"]))
    raise ValueError(f"unknown action kind {data['kind']!r}")


def _maybe_unit(unit: Unit | None) -> dict | None:
    return None if unit is None else unit_data(unit)


COVERED = {
    Unit: set(UNIT_FIELDS),
    Observation: {*GAME_FIELDS, "result", "own_units", "enemy_units"},
    SquadObservation: {
        *GAME_FIELDS,
        "result",
        "own_units",
        "enemy_units",
        "squad",
        "own_slots",
        "enemy_slots",
        "remembered",
        "objective",
        "terrain",
    },
    RememberedEnemy: {"unit", "steps_ago"},
    Objective: {"kind", "x", "y"},
    Terrain: {"trees", "water"},
    TreeSpec: {"type", "x", "y"},
    Command: {"verb", *COMMAND_FIELDS},
    SquadAction: {"verb", "unit", "target", "x", "y"},
    CommandsAction: {"commands"},
}
