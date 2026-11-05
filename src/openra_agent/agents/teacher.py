"""
not built yet
Good heuristic agent that usually wins
Used for first VLA training
"""

from openra_agent.core.interfaces import Agent, LayerAction, Memory
from openra_agent.core.types import Observation


class TeacherMemory(Memory):
    """built only from observations"""

    def update(self, observation: Observation) -> None:
        raise NotImplementedError("Not built yet")


class Teacher(Agent):
    def __init__(self, noise: float = 0.0, seed: int = 0) -> None:
        raise NotImplementedError("Not built yet")

    def make_memory(self) -> TeacherMemory:
        return TeacherMemory()

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        raise NotImplementedError("Not built yet")
