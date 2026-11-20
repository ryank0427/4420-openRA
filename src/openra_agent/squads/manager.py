"""
an Agent wrapper that runs one agent per squad, each commanding only its own squad, all in the same step
"""

from collections.abc import Callable

from openra_agent.core.interfaces import Agent, CommandsAction, LayerAction, Memory
from openra_agent.core.types import Observation

from openra_agent.battle.scenario import Scenario
from openra_agent.squads.tracker import SquadTracker


class SquadManagerMemory(Memory):
    def __init__(
        self,
        tracker: SquadTracker,
        squad_memories: dict[int, Memory],
        manager: "SquadManager",
    ) -> None:
        self.tracker = tracker
        self.squad_memories = squad_memories
        self.manager = manager

    def update(self, observation: Observation) -> None:
        self.tracker.update(observation)

        for squad, memory in self.squad_memories.items():
            squad_state = self.manager._squad_observation(
                observation,
                self.tracker,
                squad,
            )
            memory.update(squad_state)


class SquadManager(Agent):
    def __init__(self, make_squad_agent: Callable[[], Agent]) -> None:
        self.make_squad_agent = make_squad_agent
        self.scenario: Scenario | None = None
        self.squad_agents: dict[int, Agent] = {}

    def start_battle(self, scenario: Scenario) -> None:
        self.scenario = scenario

        tracker = SquadTracker(scenario)

        self.squad_agents = {
            squad: self.make_squad_agent()
            for squad in tracker.squads()
        }

    def make_memory(self) -> Memory:
        if self.scenario is None:
            raise RuntimeError("start_battle must be called before make_memory")
        
        tracker = SquadTracker(self.scenario)

        squad_memories = {
            squad: agent.make_memory()
            for squad, agent in self.squad_agents.items()
        }

        return SquadManagerMemory(tracker, squad_memories, self)
    
    def _squad_observation(
        self,
        state: Observation,
        tracker: SquadTracker,
        squad: int,
    ) -> Observation:
        own_ids = {
            actor_id
            for actor_id in tracker.own_slots(squad)
            if actor_id is not None
        }

        enemy_ids = {
            actor_id
            for actor_id in tracker.enemy_slots(squad)
            if actor_id is not None
        }

        own_units = tuple(
            unit for unit in state.own_units
            if unit.actor_id in own_ids
        )

        enemy_units = tuple(
            unit for unit in state.enemy_units
            if unit.actor_id in enemy_ids
        )

        return Observation(
            tick=state.tick,
            map_width=state.map_width,
            map_height=state.map_height,
            own_units=own_units,
            enemy_units=enemy_units,
            done=state.done,
            result=state.result,
            kills_cost=state.kills_cost,
            deaths_cost=state.deaths_cost,
            server_reward=state.server_reward,
        )

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        if not isinstance(memory, SquadManagerMemory):
            raise TypeError("SquadManager requires SquadManagerMemory")
        
        commands = []

        for squad, agent in self.squad_agents.items():
            squad_state = self._squad_observation(
                state,
                memory.tracker,
                squad
            )

            action = agent.act(
                squad_state,
                memory.squad_memories[squad]
            )

            if isinstance(action, CommandsAction):
                commands.extend(action.commands)

        return CommandsAction(tuple(commands))
