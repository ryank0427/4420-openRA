"""
not built yet
compares performance of 2 different agents
"""

from collections.abc import Sequence

from openra_agent.eval.suite import SuiteResult


def compare(baseline: Sequence[SuiteResult], candidate: Sequence[SuiteResult]) -> str:
    raise NotImplementedError("Not built yet")
