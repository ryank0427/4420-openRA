"""
workers play battles in parallel from a queue of battles shared across the pool
workers each set up their own client and agent
"""

import logging
import multiprocessing
import pickle
import queue
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from openra_agent.battle.env import BattleEnv, BattleStep, BattleSummary, play_battle
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import Scenario
from openra_agent.core.interfaces import Agent, Codec, CommandsCodec, GameClient
from openra_agent.core.live_client import LiveGameClient
from openra_agent.core.types import StepSettings

log = logging.getLogger(__name__)

MESSAGE_TIMEOUT = 150.0  # seconds a worker has to respond before timeout
RESULT_WAIT = 1.0  # seconds between checking each worker
ERROR_LENGTH = 500  # max error length saved

MakeClient = Callable[[str, int], GameClient]  # (url, ticks per step) -> GameClient
MakeAgent = Callable[[], Agent]
MakeCodec = Callable[[], Codec]


class EpisodeRecording(Protocol):

    def battle_step(self, step: BattleStep) -> None: ...

    def finish(self, summary: BattleSummary) -> None: ...

    def discard(self) -> None: ...


class BattleRecorder(Protocol):

    def start(
        self, index: int, job: "BattleJob", worker: int, attempt: int, agent: Agent
    ) -> EpisodeRecording: ...


@dataclass(frozen=True)
class BattleJob:
    scenario: Scenario
    seed: int | None = None


@dataclass(frozen=True)
class JobResult:
    index: int
    job: BattleJob
    worker: int
    attempts: int
    summary: BattleSummary | None  # None when job failed
    error: str | None = None  # error message from final attempt


def live_client(url: str, ticks_per_step: int) -> GameClient:
    return LiveGameClient(url, ticks_per_step, write_oramap, message_timeout=MESSAGE_TIMEOUT)


def play_many(
    urls: Sequence[str],
    jobs: Sequence[BattleJob],
    make_agent: MakeAgent,
    *,
    settings: StepSettings,
    weights: RewardWeights | None = None,
    make_client: MakeClient = live_client,
    make_codec: MakeCodec = CommandsCodec,
    retries: int = 1,
    processes: bool = True,
    on_result: Callable[[JobResult], None] | None = None,
    recorder: BattleRecorder | None = None,
) -> list[JobResult]:
    if not urls:
        raise ValueError("play_many needs at least one server url")
    if retries < 0:
        raise ValueError(f"retries must be at least 0, not {retries}")
    run = _Settings(settings, weights or RewardWeights(), retries, recorder)
    if not jobs:
        return []
    if not processes:
        player = _Player(0, urls[0], make_client, make_agent, make_codec, run)
        try:
            results = []
            for index, job in enumerate(jobs):
                results.append(player.play(index, job))
                if on_result is not None:
                    on_result(results[-1])
            return results
        finally:
            player.close()
    for name, value in (
        ("make_agent", make_agent),
        ("make_client", make_client),
        ("make_codec", make_codec),
        ("recorder", recorder),
    ):
        _check_picklable(name, value)
    return _in_processes(list(urls), list(jobs), make_client, make_agent, make_codec, run, on_result)


@dataclass(frozen=True)
class _Settings:
    steps: StepSettings
    weights: RewardWeights
    retries: int
    recorder: BattleRecorder | None = None


class _Player:
    """one worker's client and agent"""

    def __init__(
        self,
        worker: int,
        url: str,
        make_client: MakeClient,
        make_agent: MakeAgent,
        make_codec: MakeCodec,
        settings: _Settings,
    ) -> None:
        self.worker = worker
        self.url = url
        self.make_client = make_client
        self.settings = settings
        self.agent = make_agent()
        self.codec = make_codec()
        self.client: GameClient | None = None

    def play(self, index: int, job: BattleJob) -> JobResult:
        error = ""
        attempts = 0
        for attempts in range(1, self.settings.retries + 2):
            if self.client is None:
                self.client = self._new_client()
            env = BattleEnv(self.client, self.settings.steps.max_steps, self.settings.weights)
            recorder = self.settings.recorder
            episode = None
            try:
                if recorder is not None:
                    episode = recorder.start(index, job, self.worker, attempts, self.agent)
                summary = play_battle(
                    env,
                    job.scenario,
                    self.agent,
                    self.codec,
                    seed=job.seed,
                    on_battle_step=episode.battle_step if episode is not None else None,
                )
                if episode is not None:
                    episode.finish(summary)
            except Exception as failure:  # noqa: BLE001
                if episode is not None:
                    episode.discard()
                error = f"{type(failure).__name__}: {failure}"[:ERROR_LENGTH]
                log.warning(
                    "worker %d: %s (seed %s) failed on attempt %d: %s",
                    self.worker,
                    job.scenario.name,
                    job.seed,
                    attempts,
                    error,
                )
                self.close()
            else:
                return JobResult(index, job, self.worker, attempts, summary)
        return JobResult(index, job, self.worker, attempts, None, error)

    def _new_client(self) -> GameClient:
        ticks = self.settings.steps.ticks_per_step
        client = self.make_client(self.url, ticks)
        if client.ticks_per_step != ticks:  # a make_client that ignored the ticks it was given
            client.close()
            raise ValueError(f"make_client gave a client stepping {client.ticks_per_step} ticks, not {ticks}")
        return client

    def close(self) -> None:
        if self.client is not None:
            client, self.client = self.client, None
            try:
                client.close()
            except Exception as failure:  # noqa: BLE001 - a client that can't close is already gone
                log.debug("worker %d: closing its client failed: %r", self.worker, failure)


def _worker(
    worker: int,
    url: str,
    make_client: MakeClient,
    make_agent: MakeAgent,
    make_codec: MakeCodec,
    settings: _Settings,
    jobs: Any,
    results: Any,
) -> None:
    player = None
    try:
        player = _Player(worker, url, make_client, make_agent, make_codec, settings)
        while (item := jobs.get()) is not None:
            results.put(player.play(*item))
    except KeyboardInterrupt:
        pass
    except Exception as failure:  # noqa: BLE001 - reported to the main process, which goes on without it
        results.put(("worker failed", worker, f"{type(failure).__name__}: {failure}"[:ERROR_LENGTH]))
    finally:
        if player is not None:
            player.close()


def _in_processes(
    urls: list[str],
    jobs: list[BattleJob],
    make_client: MakeClient,
    make_agent: MakeAgent,
    make_codec: MakeCodec,
    settings: _Settings,
    on_result: Callable[[JobResult], None] | None,
) -> list[JobResult]:
    context = multiprocessing.get_context("spawn")
    job_queue, result_queue = context.Queue(), context.Queue()
    for index, job in enumerate(jobs):
        job_queue.put((index, job))
    workers = min(len(urls), len(jobs))
    for _ in range(workers):
        job_queue.put(None)
    processes = [
        context.Process(
            target=_worker,
            args=(n, urls[n], make_client, make_agent, make_codec, settings, job_queue, result_queue),
            daemon=True,
        )
        for n in range(workers)
    ]
    results: dict[int, JobResult] = {}
    worker_errors: list[str] = []
    try:
        for process in processes:
            process.start()
        while len(results) < len(jobs):
            try:
                item = result_queue.get(timeout=RESULT_WAIT)
            except queue.Empty:
                if not any(process.is_alive() for process in processes):
                    break
                continue
            if isinstance(item, tuple):
                _, worker, error = item
                log.error("worker %d failed: %s", worker, error)
                worker_errors.append(f"worker {worker} failed: {error}")
                continue
            results[item.index] = item
            if on_result is not None:
                on_result(item)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
    missing = "; ".join(worker_errors) or "its worker stopped before playing it"
    return [
        results.get(index) or JobResult(index, job, -1, 0, None, f"not played: {missing}"[:ERROR_LENGTH])
        for index, job in enumerate(jobs)
    ]


def _check_picklable(name: str, value: object) -> None:
    try:
        pickle.dumps(value)
    except Exception as failure:  # noqa: BLE001 - pickling can fail in many ways; each gets the same advice
        raise TypeError(
            f"{name} is sent to worker processes, so it must be picklable (a module-level function, a class or a "
            f"functools.partial of one, not a lambda or nested function): {failure}"
        ) from None
