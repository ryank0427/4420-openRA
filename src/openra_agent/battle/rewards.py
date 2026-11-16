"""
reward calculated based on damage taken, damage received, enemy units killed, friendly units lost, and battle result
scales reward for the starting cost of each army
scaling rewards killing 1 out of 2 total enemy units over 1 out of 5 total enemy units
scaling rewards killing 1 high cost enemy unit over 1 low cost enemy unit
reward scales with margin of victory
weight of each term can be edited in configs/default.yaml
"""

from collections.abc import Iterable
from dataclasses import dataclass

from openra_agent.battle.units import COSTS
from openra_agent.core.config import Config
from openra_agent.core.types import Observation, Unit

OUTCOMES = ("win", "draw", "lose")
WEIGHT_NAMES = ("damage", "kill", "win", "draw", "lose")


@dataclass(frozen=True)
class RewardWeights:
    damage: float = 1.0
    kill: float = 1.0
    win: float = 10.0
    draw: float = 0.0
    lose: float = -10.0

    @classmethod
    def from_config(cls, config: Config) -> "RewardWeights":
        values = config.get("battle.reward")
        return cls(**{name: float(values[name]) for name in WEIGHT_NAMES})

    def end(self, outcome: str | None) -> float:
        if outcome is None:
            return 0.0
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome {outcome!r} must be one of {', '.join(OUTCOMES)}")
        return getattr(self, outcome)


@dataclass(frozen=True)
class RewardTerms:

    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    kills: float = 0.0
    losses: float = 0.0

    def reward(self, weights: RewardWeights) -> float:
        return weights.damage * (self.damage_dealt - self.damage_taken) + weights.kill * (
            self.kills - self.losses
        )

    def __add__(self, other: "RewardTerms") -> "RewardTerms":
        return RewardTerms(
            self.damage_dealt + other.damage_dealt,
            self.damage_taken + other.damage_taken,
            self.kills + other.kills,
            self.losses + other.losses,
        )


def unit_cost(unit_type: str) -> int:
    return COSTS.get(unit_type, 0)


def army_scale(types: Iterable[str], side: str = "our") -> float:
    """total starting cost of an army"""
    total = sum(unit_cost(unit_type) for unit_type in types)
    if total <= 0:
        raise ValueError(f"can't scale rewards: none of {side} units has a cost")
    return float(total)


def reward_terms(
    before: Observation, after: Observation, own_scale: float, enemy_scale: float
) -> RewardTerms:
    dealt = _health_lost(before.enemy_units, after.enemy_units)
    taken = _health_lost(before.own_units, after.own_units)
    if after.kills_cost is not None and before.kills_cost is not None:
        kills = after.kills_cost - before.kills_cost
    else:
        kills = _cost_gone(before.enemy_units, after.enemy_units)
    if after.deaths_cost is not None and before.deaths_cost is not None:
        losses = after.deaths_cost - before.deaths_cost
    else:
        losses = _cost_gone(before.own_units, after.own_units)
    return RewardTerms(dealt / enemy_scale, taken / own_scale, kills / enemy_scale, losses / own_scale)


def step_reward(
    before: Observation, after: Observation, weights: RewardWeights, own_scale: float, enemy_scale: float
) -> float:
    return reward_terms(before, after, own_scale, enemy_scale).reward(weights)


def _health_lost(before: tuple[Unit, ...], after: tuple[Unit, ...]) -> float:
    now = {unit.actor_id: unit for unit in after}
    return sum(
        max(0.0, unit.hp - now[unit.actor_id].hp) * unit_cost(unit.type)
        for unit in before
        if unit.actor_id in now
    )


def _cost_gone(before: tuple[Unit, ...], after: tuple[Unit, ...]) -> int:
    present = {unit.actor_id for unit in after}
    return sum(unit_cost(unit.type) for unit in before if unit.actor_id not in present)
