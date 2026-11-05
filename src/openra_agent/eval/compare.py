"""
not built yet
compares performance of 2 different agents
"""

from collections.abc import Sequence

from openra_agent.core.runner import EpisodeSummary


def compare(baseline: Sequence[EpisodeSummary], candidate: Sequence[EpisodeSummary]) -> str:
    raise NotImplementedError("Not built yet")
