"""Step 5.2: play_suite plays every battle of a suite a number of times, recording where each result came from."""

import dataclasses
import json

import pytest
from fake_game import FakeGame

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.examples import small_battle
from openra_agent.battle.scenario import EnemyControl
from openra_agent.eval.suite import (
    Suite,
    SuiteResult,
    battle_seed,
    battle_tags,
    load_results,
    load_suite,
    play_suite,
    save_results,
)

SMALL = Suite("small", [small_battle(1), small_battle(2, fog=True, enemy_control=EnemyControl.HOLD)], 200, 10)


# module-level, so spawned worker processes can import them


def fake_client(url: str, ticks_per_step: int) -> FakeGame:
    return FakeGame(ticks_per_step)


class BrokenGame(FakeGame):
    def reset(self, scenario, seed=None):
        raise ConnectionError("the session was lost")


def broken_client(url: str, ticks_per_step: int) -> FakeGame:
    return BrokenGame(ticks_per_step)


def play(suite=SMALL, repeats=2, **options) -> list[SuiteResult]:
    settings = {"agent": "attack-nearest", "urls": ["fake"], "make_client": fake_client, "processes": False}
    return play_suite(suite, AttackNearest, repeats, **(settings | options))


def same(result: SuiteResult) -> SuiteResult:
    """a result without its wall-clock time, which differs between runs"""
    return dataclasses.replace(result, summary=dataclasses.replace(result.summary, seconds=0.0))


def test_every_battle_is_played_the_given_number_of_times_each_repeat_in_turn():
    results = play(repeats=3)
    assert [(r.scenario, r.repeat) for r in results] == [
        (scenario.name, repeat) for repeat in range(3) for scenario in SMALL.scenarios
    ]
    assert all(
        r.suite == "small" and r.fingerprint == SMALL.fingerprint and r.agent == "attack-nearest"
        for r in results
    )
    assert all(r.error is None and r.summary.scenario == r.scenario for r in results)
    assert all(r.summary.outcome in ("win", "lose", "draw") for r in results)


def test_each_repeat_has_its_own_seed_and_every_agent_gets_the_same_seeds():
    first, second = play(repeats=3), play(repeats=3, agent="other")
    seeds = [r.seed for r in first]
    assert seeds == [battle_seed(SMALL.fingerprint, r.scenario, r.repeat) for r in first]
    assert len(set(seeds)) == len(seeds) and seeds == [r.seed for r in second]


def test_the_seed_is_the_same_on_every_machine():
    assert battle_seed("3c762ff2e73dfc4c", "gen_100000", 0) == 707668018
    assert 0 <= battle_seed("x", "y", 7) < 2**31


def test_results_say_what_kind_of_battle_they_came_from():
    results = play(repeats=1)
    assert [r.tags for r in results] == [
        {"fog": "clear", "enemy": "hunt", "terrain": "open", "size": "3v3"},
        {"fog": "fog", "enemy": "hold", "terrain": "open", "size": "3v3"},
    ]
    assert battle_tags(load_suite("eval_v1").scenarios[3])["terrain"] == "terrain"


def test_worker_processes_give_the_same_results_as_inline():
    inline = play(repeats=2)
    parallel = play(repeats=2, urls=["fake", "fake"], processes=True)
    assert [same(r) for r in parallel] == [same(r) for r in inline]


def test_each_result_is_reported_as_it_arrives():
    seen = []
    results = play(repeats=2, on_result=seen.append)
    assert seen == results


def test_a_battle_that_cant_be_played_is_a_result_with_its_error():
    results = play(repeats=1, make_client=broken_client)
    assert [(r.summary, r.error) for r in results] == [(None, "ConnectionError: the session was lost")] * 2
    assert all(r.seed == battle_seed(SMALL.fingerprint, r.scenario, 0) for r in results)


def test_results_save_and_load_unchanged(tmp_path):
    results = play(repeats=1) + play(repeats=1, make_client=broken_client)
    path = save_results(results, tmp_path / "results" / "small.jsonl")
    assert load_results(path) == results
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["summary"]["scenario"] == "small_1"


@pytest.mark.parametrize("repeats", [0, -1, 1.5, True])
def test_repeats_must_be_a_whole_number_of_at_least_one(repeats):
    with pytest.raises(ValueError, match="repeats must be a whole number of at least 1"):
        play(repeats=repeats)


def test_an_invalid_suite_is_refused_before_anything_plays():
    with pytest.raises(ValueError, match="is invalid"):
        play(suite=dataclasses.replace(SMALL, max_steps=0))


@pytest.mark.parametrize("name", ["eval_v1", "val_v1"])
def test_every_battle_of_the_evaluation_suites_plays_to_an_end(name):
    suite = load_suite(name)
    results = play(suite=suite, repeats=1, urls=["fake"] * 4, processes=True)
    assert len(results) == len(suite.scenarios) and all(r.error is None for r in results)
    assert all(
        r.summary.outcome in ("win", "lose", "draw") and r.summary.steps <= suite.max_steps for r in results
    )
