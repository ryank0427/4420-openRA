"""
not built yet
configure specific suite for specifying what scenarios an agent will run
"""

from dataclasses import dataclass

from openra_agent.battle.scenario import Scenario
from openra_agent.core.interfaces import Agent
from openra_agent.core.runner import EpisodeSummary


@dataclass(frozen=True)
class Suite:
    name: str
    scenarios: tuple[Scenario, ...]


def load_suite(name: str) -> Suite:
    raise NotImplementedError("Not built yet")


def play_suite(agent: Agent, suite: Suite, repeats: int) -> list[EpisodeSummary]:
    raise NotImplementedError("Not built yet")
