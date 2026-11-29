"""
an Agent that runs a single policy for every squad
layer between per-squad and total game information/implementations
combines each squad's chosen action for a given step into a single game wide command
"""

import dataclasses
import logging
from collections.abc import Callable
from dataclasses import dataclass

from openra_agent.battle.scenario import Scenario
from openra_agent.battle.terrain import Terrain
from openra_agent.core.interfaces import Agent, CommandsAction, LayerAction, Memory
from openra_agent.core.types import Command, Observation
from openra_agent.squads.action import ALL_UNITS, LabelledAction, SquadAction, SquadCodec, SquadVerb, to_cell
from openra_agent.squads.objectives import DEFAULT_OBJECTIVE, Objective
from openra_agent.squads.observation import RememberedEnemy, SquadObservation
from openra_agent.squads.tracker import FORGET_AFTER, NewUnitRule, SquadTracker, join_nearest_squad

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SquadStep:
    squad: int
    view: SquadObservation
    action: LayerAction
    label: LayerAction
    commands: tuple[Command, ...]


OnSquadAction = Callable[[SquadStep], None]


class SquadMemory(Memory):
    """the tracker, each squad's memory, objective and view of the last observation"""

    def __init__(
        self,
        agent: Agent,
        scenario: Scenario | None,
        new_unit_rule: NewUnitRule = join_nearest_squad,
        forget_after: int = FORGET_AFTER,
    ) -> None:
        self.agent = agent
        self.new_unit_rule = new_unit_rule
        self.tracker = SquadTracker(scenario, forget_after)
        self.memories: dict[int, Memory] = {}
        self.views: dict[int, SquadObservation] = {}
        self.terrain = Terrain(tuple(scenario.trees), tuple(scenario.water)) if scenario else Terrain()
        self.objectives: dict[int, Objective] = (
            {squad: scenario.objective_for(squad) for squad in scenario.squads()} if scenario else {}
        )
        self.sent: dict[int, SquadAction] = {}  # each squad's last order sent, for skip_repeats

    def set_objective(self, squad: int, objective: Objective) -> None:
        if squad not in self.tracker.squads():
            raise ValueError(f"there is no squad {squad}; the squads are {self.tracker.squads()}")
        if not isinstance(objective, Objective):
            raise TypeError(f"objective must be an Objective, not {objective!r}")
        self.objectives[squad] = objective

    def update(self, observation: Observation) -> None:
        self.tracker.update(observation, self.new_unit_rule)
        squads = self.tracker.squads()
        for squad in list(self.memories):
            if squad not in squads:
                del self.memories[squad]
        for squad in list(self.objectives):
            if squad not in squads:
                del self.objectives[squad]
        for squad in list(self.sent):
            if squad not in squads:
                del self.sent[squad]
        self.views = {
            squad: squad_view(
                self.tracker,
                observation,
                squad,
                self.objectives.setdefault(squad, DEFAULT_OBJECTIVE),
                self.terrain,
            )
            for squad in squads
        }
        for squad in squads:
            if squad not in self.memories:
                self.memories[squad] = self.agent.make_memory()
            self.memories[squad].update(self.views[squad])


class SquadManager(Agent):
    def __init__(
        self,
        agent: Agent,
        new_unit_rule: NewUnitRule = join_nearest_squad,
        forget_after: int = FORGET_AFTER,
        on_squad_action: OnSquadAction | None = None,
        skip_repeats: bool = False,
    ) -> None:
        self.agent = agent  # the one policy every squad uses
        self.new_unit_rule = new_unit_rule
        self.forget_after = forget_after
        self.on_squad_action = on_squad_action
        self.skip_repeats = skip_repeats
        self.codec = SquadCodec()
        self.dropped: list[tuple[int, Command]] = []  # (squad, command) dropped this battle
        self._scenario: Scenario | None = None

    def reset(self) -> None:
        self.agent.reset()
        self.dropped = []
        self._scenario = None

    def start_battle(self, scenario: Scenario) -> None:
        self._scenario = scenario
        self.agent.start_battle(scenario)

    def make_memory(self) -> SquadMemory:
        """without start_battle there's no scenario, and new_unit_rule places every unit"""
        return SquadMemory(self.agent, self._scenario, self.new_unit_rule, self.forget_after)

    def act(self, state: Observation, memory: Memory) -> CommandsAction:
        if not isinstance(memory, SquadMemory):
            raise TypeError(
                f"SquadManager needs the SquadMemory its make_memory gave, not {type(memory).__name__}"
            )
        commands: list[Command] = []
        for squad in sorted(memory.views):
            view = memory.views[squad]
            chosen = self.agent.act(view, memory.memories[squad])
            action, label = (
                (chosen.action, chosen.label) if isinstance(chosen, LabelledAction) else (chosen, chosen)
            )
            kept = self._squad_commands(squad, view, action)
            if self.skip_repeats and isinstance(action, SquadAction) and action.verb is not SquadVerb.NO_OP:
                last = memory.sent.get(squad)
                if last is not None and same_order(last, action, view) and not _any_idle(action, view):
                    kept = []
                else:
                    memory.sent[squad] = action
            if self.on_squad_action is not None:
                self.on_squad_action(SquadStep(squad, view, action, label, tuple(kept)))
            commands += kept
        return CommandsAction(tuple(commands))

    def _squad_commands(self, squad: int, view: SquadObservation, action: LayerAction) -> list[Command]:
        if isinstance(action, SquadAction):
            return self.codec.to_commands(action, view)
        if not isinstance(action, CommandsAction):
            raise TypeError(
                f"squad agents return a SquadAction, a LabelledAction or a CommandsAction, not {type(action).__name__}"
            )
        members = {unit.actor_id for unit in view.own_units}
        kept = []
        for command in action.commands:
            if command.actor_id in members:
                kept.append(command)
                continue
            if command.actor_id is None:
                log.warning("squad %d's agent gave an order for no unit: dropped: %s", squad, command)
            else:
                log.warning(
                    "squad %d's agent ordered unit %d, which isn't in it: dropped", squad, command.actor_id
                )
            self.dropped.append((squad, command))
        return kept


def squad_view(
    tracker: SquadTracker,
    state: Observation,
    squad: int,
    objective: Objective = DEFAULT_OBJECTIVE,
    terrain: Terrain | None = None,
) -> SquadObservation:
    """
    the portion of the game's Observation relative to the squad
    """
    own = {unit.actor_id: unit for unit in state.own_units}
    visible = {unit.actor_id: unit for unit in state.enemy_units}
    own_slots = tuple(own.get(a) for a in tracker.own_slots(squad))  # dict.get(None) is None: a free slot
    slots = tracker.enemy_slots(squad)
    enemy_slots = tuple(visible.get(a) for a in slots)
    remembered = tuple(_remembered(tracker, a) if a is not None and a not in visible else None for a in slots)
    rest = sorted(
        (u for a, u in visible.items() if a not in slots),
        key=lambda u: (tracker.distance2(squad, u.cell_x, u.cell_y), u.actor_id),
    )
    game = {f.name: getattr(state, f.name) for f in dataclasses.fields(Observation)}
    return SquadObservation(
        **{
            **game,
            "own_units": tuple(unit for unit in own_slots if unit is not None),
            "enemy_units": (*(unit for unit in enemy_slots if unit is not None), *rest),
        },
        squad=squad,
        own_slots=own_slots,
        enemy_slots=enemy_slots,
        remembered=remembered,
        objective=objective,
        terrain=terrain if terrain is not None else Terrain(),
    )


def same_order(first: SquadAction, second: SquadAction, view: SquadObservation) -> bool:
    """the same verb, unit and target, and for MOVE and ATTACK_MOVE the same cell on this map"""
    if (first.verb, first.unit, first.target) != (second.verb, second.unit, second.target):
        return False
    if first.verb not in (SquadVerb.MOVE, SquadVerb.ATTACK_MOVE):
        return True
    width, height = view.map_width, view.map_height
    return (to_cell(first.x, width), to_cell(first.y, height)) == (
        to_cell(second.x, width),
        to_cell(second.y, height),
    )


def _any_idle(action: SquadAction, view: SquadObservation) -> bool:
    if action.unit == ALL_UNITS:
        ordered = [unit for unit in view.own_slots if unit is not None]
    else:
        chosen = view.own_slots[action.unit] if action.unit < len(view.own_slots) else None
        ordered = [chosen] if chosen is not None else []
    return any(unit.is_idle for unit in ordered)


def _remembered(tracker: SquadTracker, actor_id: int) -> RememberedEnemy | None:
    unit, steps = tracker.last_seen(actor_id), tracker.steps_unseen(actor_id)
    return RememberedEnemy(unit, steps) if unit is not None and steps is not None else None
