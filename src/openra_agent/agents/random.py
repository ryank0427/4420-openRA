import random

from openra_agent.core.interfaces import Agent, CommandsAction, Memory
from openra_agent.core.types import Command, Observation, Verb

VERBS = (Verb.NO_OP, Verb.MOVE, Verb.ATTACK_MOVE, Verb.ATTACK, Verb.STOP)


class RandomAgent(Agent):
    """Units pick a random action"""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def act(self, state: Observation, memory: Memory) -> CommandsAction:
        verb = self.rng.choice(VERBS)
        if verb is Verb.NO_OP or not state.own_units:
            return CommandsAction()
        unit = self.rng.choice(state.own_units).actor_id
        if verb is Verb.STOP:
            command = Command(verb, unit)
        elif verb is Verb.ATTACK:
            if not state.enemy_units:
                return CommandsAction()
            command = Command(verb, unit, target_actor_id=self.rng.choice(state.enemy_units).actor_id)
        else:
            x = self.rng.randrange(state.map_width)
            y = self.rng.randrange(state.map_height)
            command = Command(verb, unit, target_x=x, target_y=y)
        return CommandsAction((command,))
