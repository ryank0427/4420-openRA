"""
not built yet
allows implementing custom reward functions
"""

from dataclasses import dataclass

from openra_agent.core.types import Observation


@dataclass(frozen=True)
class RewardWeights:
    # temp values here for now
    damage: float = 1.0
    kill: float = 1.0
    win: float = 10.0
    draw: float = 0.0
    lose: float = -10.0


def step_reward(before: Observation, after: Observation, weights: RewardWeights) -> float:
    raise NotImplementedError("Not built yet")
