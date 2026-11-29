"""
play a suite with a named agent and save its results in a run folder
read results back from a run folder or a results file
"""

import functools
from collections.abc import Callable, Sequence
from pathlib import Path

from openra_agent.agents import make_agent
from openra_agent.battle import parallel
from openra_agent.battle.parallel import MakeClient
from openra_agent.core.config import Config
from openra_agent.core.provenance import start_run
from openra_agent.eval.suite import Suite, SuiteResult, load_results, play_suite, save_results
from openra_agent.squads.objectives import OBJECTIVE_VERSION

RESULTS = "results.jsonl"  # in a run folder


def evaluate(
    suite: Suite,
    agent: str,
    repeats: int,
    urls: Sequence[str],
    *,
    seed: int = 0,
    label: str | None = None,
    make_client: MakeClient | None = None,
    on_result: Callable[[SuiteResult], None] | None = None,
) -> list[SuiteResult]:
    """plays the suite with make_agent(agent, seed); results are labelled `label`, the agent's name by default"""
    return play_suite(
        suite,
        functools.partial(make_agent, agent, seed),
        repeats,
        agent=label or agent,
        urls=urls,
        make_client=make_client or parallel.live_client,
        processes=len(urls) > 1,
        on_result=on_result,
    )


def new_run(config: Config, suite: Suite, label: str, server_pool: dict | None = None) -> Path:
    """a run folder in paths.data/runs/, with its meta.json"""
    formats = {"objective": OBJECTIVE_VERSION}
    return start_run(config, f"eval_{suite.name}_{label}", formats, server_pool)


def save_run(results: Sequence[SuiteResult], folder: Path) -> Path:
    return save_results(results, folder / RESULTS)


def read_results(path: Path) -> list[SuiteResult]:
    """a run folder's results, or a results file"""
    file = path / RESULTS if path.is_dir() else path
    if not file.is_file():
        raise FileNotFoundError(
            f"no results in {path}: give a run folder holding {RESULTS}, or a results file"
        )
    return load_results(file)
