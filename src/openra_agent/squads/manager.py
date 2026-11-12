"""
an Agent wrapper that runs one agent per squad, each commanding only its own squad, all in the same step
"""

from collections.abc import Callable

from openra_agent.core.interfaces import Agent, LayerAction, Memory
from openra_agent.core.types import Observation


class SquadManager(Agent):
    def __init__(self, make_squad_agent: Callable[[], Agent]) -> None:
        raise NotImplementedError("Not built yet")

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        raise NotImplementedError("Not built yet")
