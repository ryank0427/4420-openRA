from openra_agent.core.interfaces import Agent, CommandsAction, Memory
from openra_agent.core.types import Command, Observation, Verb


class AttackNearest(Agent):
    """
    every idle unit attacks the nearest enemy or moves towards them if out of range
    not tested with fog causing no visible enemies
    """

    def act(self, state: Observation, memory: Memory) -> CommandsAction:
        if not state.enemy_units:
            return CommandsAction()
        commands = []
        for unit in state.own_units:
            if unit.is_idle:
                target = min(
                    state.enemy_units,
                    key=lambda e: (e.cell_x - unit.cell_x) ** 2 + (e.cell_y - unit.cell_y) ** 2,
                )
                commands.append(
                    Command(Verb.ATTACK_MOVE, unit.actor_id, target_x=target.cell_x, target_y=target.cell_y)
                )
        return CommandsAction(tuple(commands))
