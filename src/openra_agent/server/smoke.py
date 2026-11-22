"""
tiered testing to ensure project is working properly and identify sources of error
"""

import contextlib
import json
import logging
import multiprocessing
import queue
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.examples import FIVE_UNITS
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import Scenario, UnitSpec
from openra_agent.core.config import Config
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.live_client import LiveGameClient
from openra_agent.core.provenance import start_run
from openra_agent.core.runner import run_episode
from openra_agent.server.pool import Assignment, Pool, PoolError, PoolSpec, Supervisor, reset_probe

log = logging.getLogger(__name__)

MESSAGE_TIMEOUT = 150.0
GRACE = MESSAGE_TIMEOUT + 30.0
FAILURE_PAUSE = 2.0  # short delay between attempts to reconnect
STARTUP_TIMEOUT = 300.0
WARM_UP = 5.0  # seconds left out of games/s for time based calculations
MEMORY_GAMES = 50  # min number of games before memory leak check runs
MEMORY_LIMIT_MB = 5.0  # flags memory leaks over this amount


def _worker(
    assignment: Assignment, ticks_per_step: int, max_steps: int, seconds: float, events: Any, go: Any
) -> None:
    client = LiveGameClient(assignment.url, ticks_per_step, write_oramap, message_timeout=MESSAGE_TIMEOUT)
    agent, codec, scenario = AttackNearest(), CommandsCodec(), five_v_five("smoke")
    try:
        events.put(("ready", assignment.worker, assignment.server, time.time(), ""))
        if not go.wait(STARTUP_TIMEOUT):
            return
        end_at = time.time() + seconds
        while time.time() < end_at:
            try:
                summary = run_episode(
                    client, scenario, agent, codec, max_steps=max_steps, ticks_per_step=ticks_per_step
                )
            except Exception as error:
                events.put(("failure", assignment.worker, assignment.server, time.time(), repr(error)))
                time.sleep(FAILURE_PAUSE)
            else:
                events.put(("episode", assignment.worker, assignment.server, time.time(), summary.to_dict()))
    except KeyboardInterrupt:
        pass
    finally:
        client.close()


@dataclass
class Tally:
    started: float
    games: int = 0
    window_games: int = 0
    outcomes: Counter = field(default_factory=Counter)
    games_per_server: Counter = field(default_factory=Counter)
    failures: list[dict] = field(default_factory=list)
    replacements: dict[int, int] = field(default_factory=dict)
    window_seconds: float = 0.0
    killed_at: float | None = None
    games_on_killed_server_after: int = 0

    @property
    def games_per_second(self) -> float:
        return self.window_games / self.window_seconds if self.window_seconds > 0 else 0.0

    def status(self) -> str:
        elapsed = time.time() - self.started
        outcomes = ", ".join(f"{name} {count}" for name, count in sorted(self.outcomes.items())) or "none yet"
        return f"{elapsed:.0f} s: {self.games} games ({outcomes}), {len(self.failures)} failures"


def play(
    pool: Pool,
    workers: int,
    seconds: float,
    config: Config,
    run_dir: Path,
    supervisor: Supervisor | None = None,
    kill_at: float | None = None,
    memory: dict[int, list[dict]] | None = None,
) -> Tally:
    assignments = pool.assign(workers)
    context = multiprocessing.get_context("spawn")
    events = context.Queue()
    go = context.Event()
    processes = [
        context.Process(
            target=_worker,
            args=(item, pool.spec.ticks_per_step, config.get("runner.max_steps"), seconds, events, go),
            daemon=True,
        )
        for item in assignments
    ]
    try:
        for process in processes:
            process.start()
        _wait_until_ready(events, workers)
        started = time.time()
        end_at = started + seconds
        go.set()
        tally = Tally(started)
        progress_seconds = config.get("runner.progress_seconds")
        next_report = started + progress_seconds
        with (run_dir / "episodes.jsonl").open("a", encoding="utf-8") as episodes:
            while True:
                now = time.time()
                if kill_at is not None and now >= started + kill_at:
                    kill_at = None
                    log.warning("killing %s to check the pool recovers", pool.servers[0].name)
                    pool.docker.kill(pool.servers[0].name)
                    tally.killed_at = now
                try:
                    kind, worker, server, when, detail = events.get(timeout=0.5)
                except queue.Empty:
                    if not any(process.is_alive() for process in processes):
                        break
                else:
                    if kind == "episode":
                        record = {"worker": worker, "server": server, "finished_at": when, **detail}
                        episodes.write(json.dumps(record) + "\n")
                        tally.games += 1
                        tally.outcomes[detail["outcome"]] += 1
                        tally.games_per_server[server] += 1
                        if tally.killed_at is not None and when > tally.killed_at and server == 0:
                            tally.games_on_killed_server_after += 1
                        if started + WARM_UP <= when < end_at:
                            tally.window_games += 1
                    else:
                        log.error("worker %d on server %d: %s", worker, server, detail[:300])
                        tally.failures.append(
                            {"worker": worker, "server": server, "time": when, "error": detail}
                        )
                        if supervisor is not None and when < end_at and supervisor.report(server, when):
                            tally.replacements = dict(supervisor.replacements)
                            if memory is not None:
                                memory.pop(server, None)
                if time.time() >= next_report:
                    next_report += progress_seconds
                    log.info(tally.status())
                    if memory is not None:
                        _record_memory(pool, tally, run_dir, memory, keep_from=seconds / 4)
                if time.time() > end_at + GRACE:
                    log.error("workers still running %.0f s past the deadline: killing them", GRACE)
                    break
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            if process.pid is not None:
                process.join(timeout=5)
    tally.window_seconds = max(seconds - WARM_UP, 0.0)
    log.info(tally.status())
    return tally


def _wait_until_ready(events: Any, workers: int) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT
    ready = 0
    while ready < workers:
        try:
            events.get(timeout=max(deadline - time.monotonic(), 0.1))
        except queue.Empty:
            raise PoolError(f"only {ready} of {workers} workers started in {STARTUP_TIMEOUT:.0f} s") from None
        ready += 1


def _record_memory(
    pool: Pool, tally: Tally, run_dir: Path, memory: dict[int, list[dict]], keep_from: float = 0.0
) -> None:
    seconds = round(time.time() - tally.started)
    engine_mb = {}
    for server in pool.servers:
        with contextlib.suppress(PoolError):  # it may be being replaced
            engine_mb[server.index] = round(pool.engine_memory_mb(server.index))
            if seconds >= keep_from:
                games = tally.games_per_server[server.index]
                memory.setdefault(server.index, []).append({"games": games, "mb": engine_mb[server.index]})
    line = {"seconds": seconds, "games": dict(tally.games_per_server), "engine_mb": engine_mb}
    with (run_dir / "memory.jsonl").open("a", encoding="utf-8") as samples:
        samples.write(json.dumps(line) + "\n")


def memory_problems(memory: dict[int, list[dict]]) -> list[str]:
    problems = []
    for index, samples in memory.items():
        games = samples[-1]["games"] - samples[0]["games"]
        if games >= MEMORY_GAMES:
            growth = (samples[-1]["mb"] - samples[0]["mb"]) / games
            if growth > MEMORY_LIMIT_MB:
                problems.append(
                    f"server {index}: engine memory grew {growth:.1f} MB per game over {games} games"
                )
    return problems


def tier1_verdict(tally: Tally) -> list[str]:
    problems = [f"a failure: {failure['error'][:200]}" for failure in tally.failures]
    if tally.outcomes["win"] + tally.outcomes["lose"] < 1:
        problems.append(f"no battle reached a result: {dict(tally.outcomes)}")
    return problems


def _shared_problems(
    tally: Tally, workers: int, memory: dict[int, list[dict]], engine_errors: dict[int, int]
) -> list[str]:
    problems = []
    if tally.outcomes["truncated"]:
        problems.append(
            f"{tally.outcomes['truncated']} battles hit the step limit: a hunting enemy should end them"
        )
    if tally.games < workers:
        problems.append(f"only {tally.games} games from {workers} workers")
    problems += memory_problems(memory)
    problems += [f"server {index}: {count} engine errors" for index, count in engine_errors.items() if count]
    return problems


def tier2_verdict(
    tally: Tally, workers: int, memory: dict[int, list[dict]], engine_errors: dict[int, int]
) -> list[str]:
    failures = [f"a failure on server {f['server']}: {f['error'][:200]}" for f in tally.failures]
    return failures + _shared_problems(tally, workers, memory, engine_errors)


def tier3_verdict(
    tally: Tally, workers: int, memory: dict[int, list[dict]], engine_errors: dict[int, int]
) -> list[str]:
    problems = [
        f"a failure on server {f['server']}, not the killed one: {f['error'][:200]}"
        for f in tally.failures
        if f["server"] != 0
    ]
    if tally.replacements != {0: 1}:
        problems.append(f"expected exactly one replacement, of server 0, and got {tally.replacements}")
    if tally.games_on_killed_server_after < 1:
        problems.append("the replaced server played no games")
    return problems + _shared_problems(tally, workers, memory, engine_errors)


def races_verdict(rounds: Sequence[dict]) -> list[str]:
    problems = []
    for item in rounds:
        if item["failures"] or item["engine_errors"]:
            problems.append(
                f"round {item['round']}: {item['failures']} failures, {item['engine_errors']} engine errors"
            )
    if not any(item["games"] for item in rounds):
        problems.append("no games were played")
    return problems


def _pool_for(config: Config, containers: int | None = None, sessions: int | None = None) -> Pool:
    ticks = config.get("runner.ticks_per_step")
    spec = PoolSpec.from_config(
        config,
        name=config.get("smoke.pool_name"),
        base_port=config.get("smoke.base_port"),
        containers=containers or config.get("server.pool.containers"),
        sessions=sessions or config.get("server.pool.sessions"),
    )
    return Pool(spec, reset_probe(write_oramap, ticks))


def _engine_errors(pool: Pool) -> dict[int, int]:
    return {server.index: pool.engine_errors(server.index) for server in pool.servers}


def _run_tier1(pool: Pool, config: Config, run_dir: Path) -> tuple[list[str], dict]:
    client = LiveGameClient(
        pool.servers[0].url, pool.spec.ticks_per_step, write_oramap, message_timeout=MESSAGE_TIMEOUT
    )
    tally = Tally(time.time())
    try:
        summary = run_episode(
            client,
            five_v_five("smoke"),
            AttackNearest(),
            CommandsCodec(),
            max_steps=config.get("runner.max_steps"),
            ticks_per_step=pool.spec.ticks_per_step,
        )
        tally.games = 1
        tally.outcomes[summary.outcome] += 1
        (run_dir / "episodes.jsonl").write_text(json.dumps(summary.to_dict()) + "\n", encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - the verdict reports it
        tally.failures.append({"worker": 0, "server": 0, "time": time.time(), "error": repr(error)})
        summary = None
    finally:
        client.close()
    log.info("battle: %s", summary)
    return tier1_verdict(tally), {
        "battle": summary.to_dict() if summary else None,
        "failures": tally.failures,
    }


def _run_tier2(pool: Pool, config: Config, run_dir: Path) -> tuple[list[str], dict]:
    workers = pool.spec.containers * pool.spec.sessions
    memory: dict[int, list[dict]] = {}
    supervisor = Supervisor(pool, log_dir=run_dir / "logs")
    tally = play(pool, workers, config.get("smoke.tier2_seconds"), config, run_dir, supervisor, memory=memory)
    _record_memory(pool, tally, run_dir, memory)
    errors = _engine_errors(pool)
    return tier2_verdict(tally, workers, memory, errors), _details(tally, errors)


def _run_tier3(pool: Pool, config: Config, run_dir: Path) -> tuple[list[str], dict]:
    workers = pool.spec.containers * pool.spec.sessions
    seconds = config.get("smoke.tier3_seconds")
    memory: dict[int, list[dict]] = {}
    supervisor = Supervisor(pool, log_dir=run_dir / "logs")
    tally = play(pool, workers, seconds, config, run_dir, supervisor, kill_at=seconds / 2, memory=memory)
    _record_memory(pool, tally, run_dir, memory)
    errors = _engine_errors(pool)
    details = _details(tally, errors) | {"games_on_killed_server_after": tally.games_on_killed_server_after}
    return tier3_verdict(tally, workers, memory, errors), details


def _run_races(pool: Pool, config: Config, run_dir: Path) -> tuple[list[str], dict]:
    rounds = []
    total = config.get("smoke.races_rounds")
    seconds = config.get("smoke.races_round_seconds")
    for number in range(1, total + 1):
        if number > 1:
            pool.replace(0)
        tally = play(pool, pool.spec.sessions, seconds, config, run_dir)
        rounds.append(
            {
                "round": number,
                "games": tally.games,
                "failures": len(tally.failures),
                "engine_errors": pool.engine_errors(0),
                "games_per_second": round(tally.games_per_second, 2),
            }
        )
        log.info("round %d of %d: %s", number, total, rounds[-1])
        if rounds[-1]["failures"] or rounds[-1]["engine_errors"]:
            pool.save_logs(0, run_dir / "logs" / f"round-{number}")
    return races_verdict(rounds), {"rounds": rounds}


def _details(tally: Tally, engine_errors: dict[int, int]) -> dict:
    return {
        "games": tally.games,
        "games_per_second": round(tally.games_per_second, 2),
        "outcomes": dict(tally.outcomes),
        "games_per_server": dict(tally.games_per_server),
        "failures": tally.failures,
        "replacements": tally.replacements,
        "engine_errors": engine_errors,
    }


def run_tier(tier: str, config: Config) -> int:
    if tier == "1":
        pool, runner = _pool_for(config, 1, 1), _run_tier1
    elif tier == "races":
        pool, runner = _pool_for(config, 1, config.get("smoke.races_sessions")), _run_races
    else:
        pool, runner = _pool_for(config), _run_tier2 if tier == "2" else _run_tier3
    removed = pool.stop()
    if removed:
        log.warning("removed %s, left by an earlier run", ", ".join(removed))
    try:
        pool.start()
        run_dir = start_run(config, f"smoke-tier{tier}", server_pool=pool.describe())
        problems, details = runner(pool, config, run_dir)
        if problems:
            for server in pool.servers:
                pool.save_logs(server.index, run_dir / "logs")
    finally:
        pool.stop()
    result = {"tier": tier, "passed": not problems, "problems": problems, **details}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"tier {tier} {'PASSED' if not problems else 'FAILED'}: results in {run_dir}")
    for name in ("games", "games_per_second", "outcomes", "replacements", "battle"):
        if name in details:
            print(f"  {name}: {details[name]}")
    for problem in problems:
        print(f"  problem: {problem}")
    return 0 if not problems else 1


def five_v_five(name: str = "five_v_five") -> Scenario:
    """used for measuring throughput"""
    own = [UnitSpec(kind, 5 + i, 8) for i, kind in enumerate(FIVE_UNITS)]
    enemy = [UnitSpec(kind, 21 + i, 14) for i, kind in enumerate(FIVE_UNITS)]
    return Scenario(name, 32, 24, own, enemy)
