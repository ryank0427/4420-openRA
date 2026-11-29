"""Step 5.2: play_many plays battles in parallel worker processes, retrying a failed battle once."""

import dataclasses

import pytest
from fake_game import FakeGame

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.examples import small_battle
from openra_agent.battle.parallel import BattleJob, play_many
from openra_agent.battle.scenario import EnemyControl
from openra_agent.core.types import StepSettings

JOBS = [
    BattleJob(small_battle(n, enemy_control=EnemyControl.HOLD if n % 2 else EnemyControl.HUNT), seed=n)
    for n in range(6)
]
SETTINGS = {"settings": StepSettings(max_steps=300, ticks_per_step=10)}


# module-level, so spawned worker processes can import them


def fake_client(url: str, ticks_per_step: int) -> FakeGame:
    return FakeGame(ticks_per_step)


def five_tick_client(url: str, ticks_per_step: int) -> FakeGame:
    """ignores the ticks it's asked for"""
    return FakeGame(5)


_made: dict[str, int] = {}
seeds_seen: list[int | None] = []


class BrokenGame(FakeGame):
    def reset(self, scenario, seed=None):
        raise ConnectionError("the session was lost")


class SeedRecorder(FakeGame):
    def reset(self, scenario, seed=None):
        seeds_seen.append(seed)
        return super().reset(scenario, seed)


def flaky_client(url: str, ticks_per_step: int) -> FakeGame:
    """url "fail:N": the first N clients made for it can't reset; later ones work"""
    _made[url] = _made.get(url, 0) + 1
    return BrokenGame(ticks_per_step) if _made[url] <= int(url.split(":")[1]) else FakeGame(ticks_per_step)


def recording_client(url: str, ticks_per_step: int) -> FakeGame:
    return SeedRecorder(ticks_per_step)


def no_agent():
    raise RuntimeError("the model file is missing")


def same(summary):
    """a summary without its wall-clock time, which differs between runs"""
    return dataclasses.replace(summary, seconds=0.0)


def test_inline_plays_every_job_in_order():
    seen = []
    results = play_many(
        ["fake"],
        JOBS,
        AttackNearest,
        make_client=fake_client,
        processes=False,
        on_result=seen.append,
        **SETTINGS,
    )
    assert [r.index for r in results] == list(range(len(JOBS))) and seen == results
    assert all(r.job is job for r, job in zip(results, JOBS, strict=True))
    assert all(r.error is None and r.attempts == 1 and r.worker == 0 for r in results)
    assert [r.summary.scenario for r in results] == [job.scenario.name for job in JOBS]
    assert all(r.summary.outcome in ("win", "lose", "draw") for r in results)


def test_worker_processes_play_the_same_battles_as_inline():
    inline = play_many(["fake"], JOBS, AttackNearest, make_client=fake_client, processes=False, **SETTINGS)
    seen = []
    parallel = play_many(
        ["fake", "fake"], JOBS, AttackNearest, make_client=fake_client, on_result=seen.append, **SETTINGS
    )
    assert [r.index for r in parallel] == list(range(len(JOBS)))
    assert [same(r.summary) for r in parallel] == [same(r.summary) for r in inline]
    assert {r.worker for r in parallel} <= {0, 1} and sorted(r.index for r in seen) == list(range(len(JOBS)))


def test_each_jobs_seed_reaches_the_game():
    seeds_seen.clear()
    play_many(["fake"], JOBS, AttackNearest, make_client=recording_client, processes=False, **SETTINGS)
    assert seeds_seen == [job.seed for job in JOBS]


def test_a_failed_battle_is_retried_once_on_a_new_connection():
    _made.clear()
    results = play_many(
        ["fail:1"], JOBS[:2], AttackNearest, make_client=flaky_client, processes=False, **SETTINGS
    )
    assert [(r.attempts, r.error) for r in results] == [(2, None), (1, None)]
    assert _made["fail:1"] == 2  # the broken connection was replaced, and the new one kept


@pytest.mark.parametrize(("retries", "attempts"), [(1, 2), (0, 1), (2, 3)])
def test_a_battle_that_keeps_failing_returns_its_error_and_the_rest_go_on(retries, attempts):
    _made.clear()
    results = play_many(
        ["fail:99"],
        JOBS[:2],
        AttackNearest,
        make_client=flaky_client,
        retries=retries,
        processes=False,
        **SETTINGS,
    )
    assert all(r.summary is None and r.attempts == attempts for r in results)
    assert all(r.error == "ConnectionError: the session was lost" for r in results)


def test_a_worker_that_cant_start_leaves_its_battles_unplayed_with_the_reason():
    results = play_many(["fake"], JOBS[:3], no_agent, make_client=fake_client, **SETTINGS)
    assert all(r.summary is None and r.attempts == 0 for r in results)
    assert all("worker 0 failed: RuntimeError: the model file is missing" in r.error for r in results)


def test_the_settings_ticks_reach_the_client_and_a_client_ignoring_them_is_refused():
    ticks = StepSettings(max_steps=3, ticks_per_step=25)
    (result,) = play_many(
        ["fake"], JOBS[:1], AttackNearest, settings=ticks, make_client=fake_client, processes=False
    )
    assert result.summary.ticks == 3 * 25  # 3 steps of 25 ticks: the sides are too far apart to end it sooner
    with pytest.raises(ValueError, match="make_client gave a client stepping 5 ticks, not 10"):
        play_many(
            ["fake"], JOBS[:1], AttackNearest, make_client=five_tick_client, processes=False, **SETTINGS
        )


def test_what_goes_to_worker_processes_must_be_picklable():
    with pytest.raises(TypeError, match="make_agent is sent to worker processes, so it must be picklable"):
        play_many(["fake"], JOBS, lambda: AttackNearest(), make_client=fake_client, **SETTINGS)


def test_bad_arguments_are_refused_and_no_jobs_is_no_results():
    with pytest.raises(ValueError, match="at least one server url"):
        play_many([], JOBS, AttackNearest, **SETTINGS)
    with pytest.raises(ValueError, match="retries must be at least 0"):
        play_many(["fake"], JOBS, AttackNearest, retries=-1, **SETTINGS)
    assert play_many(["fake"], [], AttackNearest, **SETTINGS) == []
