from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from openra_agent.core.interfaces import Agent, Codec, GameClient
from openra_agent.core.types import Command, Observation

if TYPE_CHECKING:
    from openra_agent.battle.scenario import Scenario

OnStep = Callable[
    [int, Observation, list[Command], Observation], None
]  # step number, before, commands, after


@dataclass(frozen=True)
class EpisodeSummary:
    scenario: str
    outcome: str  # "win"|"lose"|"truncated" if step limit was reached
    steps: int
    ticks: int
    own_units_left: int
    enemy_units_seen_left: int
    seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


def run_episode(
    client: GameClient,
    scenario: Scenario,
    agent: Agent,
    codec: Codec,
    *,
    max_steps: int,
    ticks_per_step: int,
    on_step: OnStep | None = None,
) -> EpisodeSummary:
    """episodes are currently 1 battle"""
    started = time.monotonic()
    if hasattr(agent, "start_battle"):
        agent.start_battle(scenario)
    agent.reset()
    agent.start_battle(scenario)
    memory = agent.make_memory()
    observation = client.reset(scenario)
    steps = 0
    while not observation.done and steps < max_steps:
        memory.update(observation)
        action = agent.act(observation, memory)
        commands = codec.to_commands(action, observation)
        before = observation
        observation = client.step(commands, ticks_per_step)
        steps += 1
        if on_step is not None:
            on_step(steps, before, commands, observation)
    return EpisodeSummary(
        scenario=scenario.name,
        outcome=observation.result.value if observation.result else "truncated",
        steps=steps,
        ticks=observation.tick,
        own_units_left=len(observation.own_units),
        enemy_units_seen_left=len(observation.enemy_units),
        seconds=round(time.monotonic() - started, 3),
    )
