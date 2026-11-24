"""
Some parts need to be built
Good heuristic agent that usually wins
Used for first VLA training
"""
import random 

from openra_agent.core.interfaces import Agent, CommandsAction, LayerAction, Memory
from openra_agent.core.types import Command, Observation, Unit, Verb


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
        self.noise = noise
        self.rng = random.Random(seed)

    def make_memory(self) -> TeacherMemory:
        return TeacherMemory()

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        if not isinstance(memory, TeacherMemory):
            raise TypeError("Teacher requires TeacherMemory")
        
        commands = []

        if not state.own_units:
            return CommandsAction()
        
        if state.enemy_units:
            for unit in state.own_units:
                enemy = min(
                    state.enemy_units,
                    key=lambda e: (
                        (e.cell_x - unit.cell_x) ** 2
                        + (e.cell_y - unit.cell_y) ** 2
                    ),
                )

                commands.append(
                    Command(
                        verb=Verb.ATTACK,
                        actor_id=unit.actor_id,
                        target_actor_id=enemy.actor_id
                    )
                )

        elif memory.last_seen_enemies:
            enemy = max(
                memory.last_seen_enemies.values(),
                key=lambda e: memory.last_seen_ticks[e.actor_id],
            )

            for unit in state.own_units:
                commands.append(
                    Command(
                        verb=Verb.ATTACK_MOVE,
                        actor_id=unit.actor_id,
                        target_x=enemy.cell_x,
                        target_y=enemy.cell_y,
                    )
                )

        else:
            for unit in state.own_units:
                commands.append(
                    Command(
                        verb=Verb.ATTACK_MOVE,
                        actor_id=unit.actor_id,
                        target_x=state.map_width // 2,
                        target_y=state.map_height // 2,
                    )
                )

        return CommandsAction(tuple(commands))