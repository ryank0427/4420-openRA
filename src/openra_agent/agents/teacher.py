"""
Some parts need to be built
Good heuristic agent that usually wins
Used for first VLA training
"""

from openra_agent.core.interfaces import Agent, LayerAction, Memory
from openra_agent.core.types import Observation, Unit


class TeacherMemory(Memory):
    """Stores enemy information from previous observations"""

    def __init__(self) -> None:
        self.last_seen_enemies: dict[int, Unit] = {}
        self.last_seen_ticks: dict[int, int] = {}

    def update(self, observation: Observation) -> None:
        for enemy in observation.enemy_units:
            self.last_seen_enemies[enemy.actor_id] = enemy
            self.last_seen_ticks[enemy.actor_id] = observation.tick


class Teacher(Agent):
    def __init__(self, noise: float = 0.0, seed: int = 0) -> None:
        raise NotImplementedError("Not built yet")

    def make_memory(self) -> TeacherMemory:
        return TeacherMemory()

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        raise NotImplementedError("Not built yet")
