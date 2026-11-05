"""
not built yet
"""

from dataclasses import dataclass

from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import Scenario
from openra_agent.core.interfaces import GameClient
from openra_agent.core.types import Command, Observation


@dataclass(frozen=True)
class BattleStep:

    observation: Observation
    reward: float # can use reward from openRA-RL or make custom
    done: bool
    outcome: str | None  # "win"|"lose"|"draw"|None


class BattleEnv:
    def __init__(
        self, client: GameClient, max_steps: int, ticks_per_step: int, weights: RewardWeights
    ) -> None:
        raise NotImplementedError("Not built yet")

    def reset(self, scenario: Scenario) -> Observation:
        raise NotImplementedError("Not built yet")

    def step(self, commands: list[Command]) -> BattleStep:
        raise NotImplementedError("Not built yet")
