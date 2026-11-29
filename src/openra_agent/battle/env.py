"""
environment for a single battle
reset uploads a scenario's map

play_battle runs one agent through a battle and returns a BattleSummary
"""

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field

from openra_agent.battle.rewards import RewardTerms, RewardWeights, army_scale, reward_terms, unit_cost
from openra_agent.battle.scenario import Scenario
from openra_agent.core.interfaces import Agent, Codec, GameClient
from openra_agent.core.runner import OnStep
from openra_agent.core.types import Command, Observation

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BattleStep:
    observation: Observation
    reward: float  # end reward added on final step
    done: bool
    outcome: str | None  # "win"|"lose"|"draw" on final step OW None
    terms: RewardTerms = field(default_factory=RewardTerms)
    server_reward: float | None = None  # reward calculated by openRA-RL


OnBattleStep = Callable[[BattleStep], None]


class BattleEnv:
    def __init__(self, client: GameClient, max_steps: int, weights: RewardWeights) -> None:
        """each step advances the game by the client's ticks_per_step"""
        if max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, not {max_steps}")
        self.client = client
        self.max_steps = max_steps
        self.weights = weights
        self.own_scale = 1.0
        self.enemy_scale = 1.0
        self.steps = 0
        self.outcome: str | None = None
        self._last: Observation | None = None

    @property
    def done(self) -> bool:
        return self.outcome is not None

    def reset(self, scenario: Scenario, seed: int | None = None) -> Observation:
        self.own_scale = army_scale(spec.type for spec in scenario.own)
        self.enemy_scale = army_scale((spec.type for spec in scenario.enemy), side="the enemy's")
        self.steps = 0
        self.outcome = None
        self._last = None
        observation = self.client.reset(scenario, seed=seed)
        self._last = observation
        self.outcome = _outcome(observation) if observation.done else None
        return observation

    def step(self, commands: list[Command]) -> BattleStep:
        if self._last is None:
            raise RuntimeError("step() before reset()")
        if self.done:
            raise RuntimeError(f"the battle is over ({self.outcome}): reset() first")
        before = self._last
        after = self.client.step(commands)
        self.steps += 1
        self._last = after
        if after.done:
            self.outcome = _outcome(after)
        elif self.steps >= self.max_steps:
            self.outcome = "draw"
        terms = reward_terms(before, after, self.own_scale, self.enemy_scale)
        return BattleStep(
            observation=after,
            reward=terms.reward(self.weights) + self.weights.end(self.outcome),
            done=self.done,
            outcome=self.outcome,
            terms=terms,
            server_reward=after.server_reward,
        )


@dataclass(frozen=True)
class BattleSummary:
    scenario: str
    outcome: str
    steps: int
    ticks: int
    reward: float  # sum of every step's reward, end bonus included
    damage_dealt: float
    damage_taken: float
    kills: float
    losses: float
    own_units: int  # at the start
    own_units_lost: int
    own_units_left: int  # friendly units alive at end of battle
    # health x cost of our units alive at the end, over our starting army's cost: 1.0 untouched, 0.0 wiped out;
    # the margin of victory, since a win that keeps every unit at low health is still a narrow one
    own_health_left: float
    own_cost_lost: int
    enemy_cost_killed: int
    enemy_units_seen_left: int
    invalid_actions: int
    server_reward: float | None
    seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


def play_battle(
    env: BattleEnv,
    scenario: Scenario,
    agent: Agent,
    codec: Codec,
    on_step: OnStep | None = None,
    seed: int | None = None,
    on_battle_step: OnBattleStep | None = None,
) -> BattleSummary:
    """on_battle_step gets each step's BattleStep, with its reward, after on_step"""
    started = time.monotonic()
    agent.reset()
    agent.start_battle(scenario)
    memory = agent.make_memory()
    first = observation = env.reset(scenario, seed=seed)
    totals = RewardTerms()
    reward = env.weights.end(env.outcome)
    server_rewards: list[float] = []
    while not env.done:
        memory.update(observation)
        commands = codec.to_commands(agent.act(observation, memory), observation)
        step = env.step(commands)
        if on_step is not None:
            on_step(env.steps, observation, commands, step.observation)
        if on_battle_step is not None:
            on_battle_step(step)
        observation = step.observation
        totals += step.terms
        reward += step.reward
        if step.server_reward is not None:
            server_rewards.append(step.server_reward)
    return BattleSummary(
        scenario=scenario.name,
        outcome=env.outcome or "draw",
        steps=env.steps,
        ticks=observation.tick,
        reward=round(reward, 6),
        damage_dealt=round(totals.damage_dealt, 6),
        damage_taken=round(totals.damage_taken, 6),
        kills=round(totals.kills, 6),
        losses=round(totals.losses, 6),
        own_units=len(first.own_units),
        own_units_lost=len(first.own_units) - len(observation.own_units),
        own_units_left=len(observation.own_units),
        own_health_left=round(health_left(observation, env.own_scale), 6),
        own_cost_lost=round(totals.losses * env.own_scale),
        enemy_cost_killed=round(totals.kills * env.enemy_scale),
        enemy_units_seen_left=len(observation.enemy_units),
        invalid_actions=len(env.client.rejected),
        server_reward=round(sum(server_rewards), 6) if server_rewards else None,
        seconds=round(time.monotonic() - started, 3),
    )


def summarize(summaries: Sequence[BattleSummary]) -> dict:
    wins = [s for s in summaries if s.outcome == "win"]
    return {
        "battles": len(summaries),
        "win": len(wins),
        "draw": sum(s.outcome == "draw" for s in summaries),
        "lose": sum(s.outcome == "lose" for s in summaries),
        "units_lost_per_win": round(sum(s.own_units_lost for s in wins) / len(wins), 3) if wins else None,
        "mean_reward": round(sum(s.reward for s in summaries) / len(summaries), 3) if summaries else None,
        "invalid_actions": sum(s.invalid_actions for s in summaries),
    }


def health_left(observation: Observation, own_scale: float) -> float:
    return sum(unit.hp * unit_cost(unit.type) for unit in observation.own_units) / own_scale


def _outcome(observation: Observation) -> str:
    if observation.result is None:
        log.warning("the game ended at tick %d with no winner", observation.tick)
        return "draw"
    return observation.result.value
