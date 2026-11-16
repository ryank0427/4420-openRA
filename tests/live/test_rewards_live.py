"""Step 3.2 on the real server: battles end in a win, loss or draw, reward sums rank wins above draws above
losses, and big wins above narrow ones."""

import contextlib

import pytest
from support import TICKS, TIMEOUT, server_url

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.env import BattleEnv, BattleSummary, play_battle
from openra_agent.battle.examples import small_battle
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.rewards import RewardWeights, unit_cost
from openra_agent.battle.scenario import EnemyControl, Scenario
from openra_agent.core.interfaces import Agent, CommandsAction, CommandsCodec
from openra_agent.core.live_client import LiveGameClient

pytestmark = pytest.mark.live

FIGHTS = 30  # battles played to a result: wins and losses
QUIET = 5  # an idle agent against a holding enemy: draws where nothing happens
CUT_SHORT = 10  # fights stopped part-way: draws with damage on both sides, the hardest to rank
CUT_SHORT_STEPS = 25


class Idle(Agent):
    def act(self, state, memory):
        return CommandsAction()


def fight(seed: int, **options) -> Scenario:
    """2-5 a side, the counts varying with the seed so both sides win some"""
    return small_battle(seed, own_units=2 + seed % 4, enemy_units=2 + (seed // 4) % 4, **options)


@contextlib.contextmanager
def env(max_steps: int):
    client = LiveGameClient(server_url(), TICKS, write_oramap, message_timeout=TIMEOUT)
    try:
        yield BattleEnv(client, max_steps, TICKS, RewardWeights())
    finally:
        client.close()


def cost(units) -> int:
    return sum(unit_cost(spec.type) for spec in units)


def sample() -> list[tuple[Scenario, BattleSummary]]:
    played = []
    with env(1500) as battles:
        for seed in range(FIGHTS):
            scenario = fight(seed)
            played.append((scenario, play_battle(battles, scenario, AttackNearest(), CommandsCodec())))
    with env(60) as battles:
        for seed in range(QUIET):
            scenario = fight(seed, enemy_control=EnemyControl.HOLD)
            played.append((scenario, play_battle(battles, scenario, Idle(), CommandsCodec())))
    with env(CUT_SHORT_STEPS) as battles:
        for seed in range(100, 100 + CUT_SHORT):
            scenario = fight(seed)
            played.append((scenario, play_battle(battles, scenario, AttackNearest(), CommandsCodec())))
    return played


@pytest.fixture(scope="module")
def played():
    return sample()


def test_every_battle_ends_in_a_win_loss_or_draw(played):
    assert {s.outcome for _, s in played} == {"win", "draw", "lose"}
    for scenario, s in played:
        assert s.outcome in ("win", "draw", "lose") and s.steps >= 1, (scenario.name, s)
        if s.outcome == "draw":
            assert s.steps in (60, CUT_SHORT_STEPS), (scenario.name, s)


def test_reward_sums_rank_wins_above_draws_above_losses(played):
    rewards = {o: [s.reward for _, s in played if s.outcome == o] for o in ("win", "draw", "lose")}
    assert all(rewards.values()), {o: len(r) for o, r in rewards.items()}  # the sample has all three
    assert min(rewards["win"]) > max(rewards["draw"]), rewards
    assert min(rewards["draw"]) > max(rewards["lose"]), rewards


def test_big_wins_score_above_narrow_ones(played):
    """margin of victory is how much of our army's health is left: a win that keeps every unit but ends with
    them badly hurt is a narrow one, so units lost alone doesn't measure it"""
    wins = sorted((s for _, s in played if s.outcome == "win"), key=lambda s: -s.own_health_left)
    assert len(wins) >= 6, len(wins)
    third = len(wins) // 3
    big, narrow = wins[:third], wins[-third:]
    # the thirds really differ
    assert big[-1].own_health_left > narrow[0].own_health_left, [s.own_health_left for s in wins]
    assert min(s.reward for s in big) > max(s.reward for s in narrow), (
        [(s.own_health_left, s.reward) for s in big],
        [(s.own_health_left, s.reward) for s in narrow],
    )


def test_the_servers_kill_and_death_costs_add_up_to_the_armies(played):
    for scenario, s in played:
        if s.outcome == "win":  # the whole enemy army, which scales to 1.0
            assert s.enemy_cost_killed == cost(scenario.enemy) and s.kills == pytest.approx(1.0), (
                scenario.name,
                s,
            )
        if s.outcome == "lose":
            assert s.own_cost_lost == cost(scenario.own) and s.losses == pytest.approx(1.0), (
                scenario.name,
                s,
            )
            assert s.own_units_lost == s.own_units and s.own_health_left == 0.0, (scenario.name, s)
        assert s.invalid_actions == 0, (scenario.name, s)
        assert s.server_reward is not None, (scenario.name, s)
