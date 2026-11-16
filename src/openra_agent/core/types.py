from dataclasses import dataclass
from enum import Enum


class Verb(Enum):
    """matches `ActionType` from OpenRA-RL"""

    NO_OP = "no_op"
    MOVE = "move"
    ATTACK_MOVE = "attack_move"
    ATTACK = "attack"
    STOP = "stop"
    HARVEST = "harvest"
    BUILD = "build"
    TRAIN = "train"
    DEPLOY = "deploy"
    SELL = "sell"
    REPAIR = "repair"
    PLACE_BUILDING = "place_building"
    CANCEL_PRODUCTION = "cancel_production"
    SET_RALLY_POINT = "set_rally_point"
    GUARD = "guard"
    SET_STANCE = "set_stance"
    ENTER_TRANSPORT = "enter_transport"
    UNLOAD = "unload"
    POWER_DOWN = "power_down"
    SET_PRIMARY = "set_primary"
    SURRENDER = "surrender"


@dataclass(frozen=True)
class Command:
    """
    matches `CommandModel` from OpenRA-RL
    """

    verb: Verb
    actor_id: int | None = None
    target_actor_id: int | None = None
    target_x: int | None = None
    target_y: int | None = None
    item_type: str | None = None
    queued: bool = False


class Result(Enum):
    WIN = "win"
    LOSE = "lose"


@dataclass(frozen=True)
class Unit:
    actor_id: int
    type: str
    cell_x: int
    cell_y: int
    hp: float  # fraction of full health, 0-1
    attack_range: float  # in cells
    is_idle: bool


@dataclass(frozen=True)
class Observation:
    """from perspective of agent, enemy_units outside of view should not be visible"""

    tick: int
    map_width: int
    map_height: int
    own_units: tuple[Unit, ...]
    enemy_units: tuple[Unit, ...]
    done: bool = False
    result: Result | None = None
    kills_cost: int | None = None  # total cost of the enemy units killed
    deaths_cost: int | None = None  # total cost of friendly units killed
    server_reward: float | None = None  # reward calculated by openRA-RL
