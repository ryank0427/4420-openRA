"""
component that communicates between agents and servers
agent -> layer action -> codec -> `Command`s -> `GameClient`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol
from abc import ABC, abstractmethod

from openra_agent.core.types import Command, Observation

if TYPE_CHECKING:
    from openra_agent.battle.scenario import Scenario


class GameClient(Protocol):
    rejected: list[Command]  # commands refused this episode
    ticks_per_step: int  # game ticks each step advances, set when the client is made

    def reset(self, scenario: Scenario, seed: int | None = None) -> Observation: ...

    def step(self, commands: list[Command]) -> Observation: ...

    def close(self) -> None: ...


class Memory:
    def update(self, observation: Observation) -> None:
        pass


class LayerAction:
    """agent output standardized for all agents"""


class Agent(ABC):
    """
    abstract parent to all decision-making agents and to SquadManager
    every Agent must implement act():
        calling act() performs the Agent's decision-making logic
    """

    def start_battle(self, scenario: Scenario) -> None:
        """Give the agent the scenario before the battle starts"""

    def reset(self) -> None:
        """clear at episode start"""

    def make_memory(self) -> Memory:
        return Memory()

    @abstractmethod
    def act(self, state: Observation, memory: Memory) -> LayerAction:
        """runs decision-making logic for a step"""
        pass


class Codec(Protocol):
    """Turns one layer's action into commands for the current state."""

    def to_commands(self, action: LayerAction, state: Observation) -> list[Command]: ...


@dataclass(frozen=True)
class CommandsAction(LayerAction):
    """
    commands that can be returned by a VLA
    currently placeholder until agent type specific commands are implemented (see squads/actions.py)
    """

    commands: tuple[Command, ...] = ()


class CommandsCodec:
    """
    converts VLA actions into commands for the server
    currently placeholder until agent type specific commands are are implemented (see squads/actions.py)
    """

    def to_commands(self, action: LayerAction, state: Observation) -> list[Command]:
        if not isinstance(action, CommandsAction):
            raise TypeError(f"CommandsCodec can't encode {type(action).__name__}")
        return list(action.commands)
