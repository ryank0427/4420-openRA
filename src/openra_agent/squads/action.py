"""
not built yet
specific behavior for squad agents
"""
from openra_agent.squads.tracker import SquadTracker
from dataclasses import dataclass
from enum import Enum

from openra_agent.core.interfaces import LayerAction
from openra_agent.core.types import Command, Observation, Verb

ALL_UNITS = -1


class SquadVerb(Enum):
    NO_OP = 0
    MOVE = 1
    ATTACK_MOVE = 2
    ATTACK = 3
    STOP = 4


@dataclass(frozen=True)
class SquadAction(LayerAction):
    verb: SquadVerb = SquadVerb.NO_OP
    unit: int = ALL_UNITS  # an own slot, or ALL_UNITS
    target: int = 0  # an enemy slot, for ATTACK
    x: float = 0.5
    y: float = 0.5


def encode(action: SquadAction) -> list[float]:
    raise NotImplementedError("Not built yet")


def decode(numbers: list[float]) -> SquadAction:
    raise NotImplementedError("Not built yet")


class SquadCodec:
    """converts `SquadAction` to `Command' using `core.interfaces.Codec`"""
    def __init__(self, tracker: SquadTracker, squad: int) -> None:
        self.tracker = tracker
        self.squad = squad

    def to_commands(self, action: LayerAction, state: Observation) -> list[Command]:
        if not isinstance(action, SquadAction):
            raise TypeError("SquadCodec requires a SquadAction")
        
        if action.verb == SquadVerb.NO_OP:
            return []
        
        own_slots = self.tracker.own_slots(self.squad)

        if action.unit == ALL_UNITS:
            actor_ids = [
                actor_id 
                for actor_id in own_slots
                if actor_id is not None
            ]
        else:
            actor_id = own_slots[action.unit]
            actor_ids = [] if actor_id is None else [actor_id]

        if action.verb == SquadVerb.STOP:
            return [
                Command(Verb.STOP, actor_id=actor_id)
                for actor_id in actor_ids
            ]
        
        if action.verb in (SquadVerb.MOVE, SquadVerb.ATTACK_MOVE):
            verb = (
                Verb.MOVE
                if action.verb == SquadVerb.MOVE
                else Verb.ATTACK_MOVE
            )

            target_x = int(action.x * state.map_width)
            target_y = int(action.y * state.map_height)

            return [
                Command(
                    verb,
                    actor_id=actor_id,
                    target_x=target_x,
                    target_y=target_y,
                )
                for actor_id in actor_ids
            ]
        
        if action.verb == SquadVerb.ATTACK:
            enemy_slots = self.tracker.enemy_slots(self.squad)
            target_actor_id = enemy_slots[action.target]

            if target_actor_id is None:
                return []
            
            return [
                Command(
                    Verb.ATTACK,
                    actor_id=actor_id,
                    target_actor_id=target_actor_id,
                )
                for actor_id in actor_ids
            ]
    
        raise NotImplementedError("Squad verb not built yet")
