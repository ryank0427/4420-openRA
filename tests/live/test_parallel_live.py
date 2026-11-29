"""
Step 5.2 on the real server: a reset seed replays a battle exactly, play_many plays battles on several sessions at once,
and play_suite gives the same results every time it plays a suite
"""

import dataclasses
import functools

import pytest
from support import TICKS, TIMEOUT, server_url

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.generator import GeneratorOptions, generate
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.parallel import BattleJob, play_many
from openra_agent.battle.rewards import RewardWeights
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.live_client import LiveGameClient
from openra_agent.core.types import StepSettings
from openra_agent.eval.mixes import COMBINATIONS
from openra_agent.eval.suite import Suite, load_suite, play_suite

pytestmark = pytest.mark.live

# 4 a side, hunting: enough happens that unseeded runs differ every time (checked while building 5.2)
BATTLE = generate(11, GeneratorOptions(own_count=(4, 4), enemy_count=(4, 4)))
WORKERS = 2  # the default pool runs 2 sessions


def trace(seed: int | None) -> list:
    """every step's tick and every unit's id, cell and health"""
    steps = []

    def record(n, before, commands, after):
        units = (*after.own_units, *after.enemy_units)
        steps.append((after.tick, sorted((u.actor_id, u.cell_x, u.cell_y, round(u.hp, 3)) for u in units)))

    client = LiveGameClient(server_url(), TICKS, write_oramap, message_timeout=TIMEOUT)
    try:
        env = BattleEnv(client, 300, RewardWeights())
        play_battle(env, BATTLE, AttackNearest(), CommandsCodec(), on_step=record, seed=seed)
    finally:
        client.close()
    return steps


def test_the_same_seed_replays_a_battle_step_for_step_and_another_seed_doesnt():
    first, again, other = trace(123), trace(123), trace(456)
    assert first == again
    assert first != other


def test_play_many_plays_battles_on_several_sessions_at_once():
    jobs = [BattleJob(BATTLE, seed=seed) for seed in (1, 2, 3, 4)]
    results = play_many([server_url()] * WORKERS, jobs, AttackNearest, settings=StepSettings(300, TICKS))
    assert [r.index for r in results] == [0, 1, 2, 3]
    assert all(r.error is None and r.attempts == 1 for r in results), [r.error for r in results]
    assert {r.worker for r in results} <= set(range(WORKERS))
    assert all(
        r.summary.outcome in ("win", "lose", "draw") and r.summary.invalid_actions == 0 for r in results
    )


def one_of_each_combination() -> Suite:
    val = load_suite("val_v1")
    picked = [next(s for s in val.scenarios if (s.fog, s.enemy_control.value) == c) for c in COMBINATIONS]
    return dataclasses.replace(val, name="val_sample", scenarios=tuple(picked))


def test_play_suite_gives_the_same_results_every_time_it_plays_a_suite():
    suite = one_of_each_combination()
    play = functools.partial(
        play_suite, suite, AttackNearest, 1, agent="attack-nearest", urls=[server_url()] * WORKERS
    )
    first, second = play(), play()
    assert all(r.error is None for r in (*first, *second)), [r.error for r in (*first, *second)]

    def comparable(results):
        return [(r.scenario, r.seed, dataclasses.replace(r.summary, seconds=0.0)) for r in results]

    assert comparable(first) == comparable(second)
    assert all(r.summary.outcome in ("win", "lose", "draw") for r in first)
