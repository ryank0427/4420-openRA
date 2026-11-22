"""
an Agent that runs a single policy for every squad
layer between per-squad and total game information/implementations
combines each squad's chosen action for a given step into a single game wide command
"""

import dataclasses
import logging

from openra_agent.battle.scenario import Scenario
from openra_agent.core.interfaces import Agent, CommandsAction, LayerAction, Memory
from openra_agent.core.types import Command, Observation
from openra_agent.squads.tracker import FORGET_AFTER, NewUnitRule, SquadTracker, join_nearest_squad

log = logging.getLogger(__name__)


class SquadMemory(Memory):
    """the tracker, each squad's memory, and each squad's view of the last observation"""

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
        self.views: dict[int, Observation] = {}

    def update(self, observation: Observation) -> None:
        self.tracker.update(observation, self.new_unit_rule)
        squads = self.tracker.squads()
        for squad in list(self.memories):
            if squad not in squads:
                del self.memories[squad]
        self.views = {squad: squad_view(self.tracker, observation, squad) for squad in squads}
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
    ) -> None:
        self.agent = agent  # the one policy every squad uses
        self.new_unit_rule = new_unit_rule
        self.forget_after = forget_after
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
            action = self.agent.act(view, memory.memories[squad])
            commands += self._squad_commands(squad, view, action)
        return CommandsAction(tuple(commands))

    def _squad_commands(self, squad: int, view: Observation, action: LayerAction) -> list[Command]:
        """one squad's action as commands for its own units only; 4.3's SquadAction will be converted here"""
        if not isinstance(action, CommandsAction):
            raise TypeError(f"squad agents return CommandsAction for now, not {type(action).__name__}")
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


def squad_view(tracker: SquadTracker, state: Observation, squad: int) -> Observation:
    """
    creates an Observation for a given squad that includes only the information relevant to that squad
    pulls the relevant information from the Observation of the entire game state
    """
    own = {unit.actor_id: unit for unit in state.own_units}
    visible = {unit.actor_id: unit for unit in state.enemy_units}
    slots = tracker.enemy_slots(squad)
    slotted = [visible[a] for a in slots if a in visible]
    rest = sorted(
        (u for a, u in visible.items() if a not in slots),
        key=lambda u: (tracker.distance2(squad, u.cell_x, u.cell_y), u.actor_id),
    )
    return dataclasses.replace(
        state,
        own_units=tuple(own[a] for a in tracker.members(squad)),
        enemy_units=(*slotted, *rest),
    )
