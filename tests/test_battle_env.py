"""Step 3.2: the reward, the battle environment, its summaries, and where the server's numbers come in."""

import pytest
from fake_game import FakeGame
from openra_env.models import MilitaryInfo
from test_live_client import TANK, StandIn, client_with, raw

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.env import BattleEnv, health_left, play_battle, summarize
from openra_agent.battle.examples import small_battle
from openra_agent.battle.rewards import (
    RewardTerms,
    RewardWeights,
    army_scale,
    reward_terms,
    step_reward,
    unit_cost,
)
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.core.config import ConfigError, load_config
from openra_agent.core.interfaces import Agent, CommandsAction, CommandsCodec
from openra_agent.core.types import Command, Observation, Result, Unit, Verb

WEIGHTS = RewardWeights()


def unit(actor_id: int, unit_type: str, hp: float = 1.0) -> Unit:
    return Unit(actor_id, unit_type, 5, 5, hp, 5.0, True)


def observe(own=(), enemy=(), kills=None, deaths=None, done=False, result=None) -> Observation:
    return Observation(10, 32, 24, tuple(own), tuple(enemy), done, result, kills, deaths)


class Idle(Agent):
    """gives no orders"""

    def act(self, state, memory):
        return CommandsAction()


class OrdersTheEnemy(Agent):
    """orders an enemy unit every step, which the game refuses"""

    def act(self, state, memory):
        return CommandsAction(tuple(Command(Verb.STOP, enemy.actor_id) for enemy in state.enemy_units[:1]))


# ---- the reward


def test_the_config_holds_the_weights_and_can_change_them():
    assert RewardWeights.from_config(load_config()) == RewardWeights(1.0, 1.0, 10.0, 0.0, -10.0)
    changed = RewardWeights.from_config(
        load_config(overrides=["battle.reward.draw=-2", "battle.reward.win=5"])
    )
    assert (changed.draw, changed.win, changed.lose) == (-2.0, 5.0, -10.0)
    with pytest.raises(ConfigError, match="unknown key 'battle.reward.bonus'"):
        load_config(overrides=["battle.reward.bonus=1"])


@pytest.mark.parametrize(("outcome", "bonus"), [("win", 10.0), ("draw", 0.0), ("lose", -10.0), (None, 0.0)])
def test_the_end_bonus(outcome, bonus):
    assert WEIGHTS.end(outcome) == bonus


def test_an_unknown_outcome_is_an_error():
    with pytest.raises(ValueError, match="'truncated' must be one of win, draw, lose"):
        WEIGHTS.end("truncated")


def test_damage_is_health_lost_times_cost_as_a_fraction_of_the_army_it_hit():
    before = observe([unit(1, "1tnk"), unit(2, "e1")], [unit(3, "e3"), unit(4, "2tnk")])
    after = observe([unit(1, "1tnk", 0.5), unit(2, "e1", 1.0)], [unit(3, "e3", 0.25), unit(4, "2tnk", 0.8)])
    terms = reward_terms(before, after, own_scale=800, enemy_scale=1150)
    assert terms.damage_taken == pytest.approx(0.5 * 700 / 800)  # of our army
    assert terms.damage_dealt == pytest.approx((0.75 * 300 + 0.2 * 850) / 1150)  # of the enemy's
    assert (terms.kills, terms.losses) == (0.0, 0.0)
    reward = step_reward(before, after, WEIGHTS, 800, 1150)
    assert reward == pytest.approx(terms.damage_dealt - terms.damage_taken)


def test_healing_is_not_negative_damage():
    terms = reward_terms(observe([unit(1, "e1", 0.5)]), observe([unit(1, "e1", 0.9)]), 100, 100)
    assert terms.damage_taken == 0.0


def test_kills_and_losses_come_from_the_servers_counts_which_fog_does_not_hide():
    # one enemy vanished: under fog it may be alive; only kills_cost says whether it died
    before = observe([unit(1, "e1")], [unit(3, "e3"), unit(4, "e1")], kills=0, deaths=0)
    hidden = observe([unit(1, "e1")], [unit(3, "e3")], kills=0, deaths=0)
    killed = observe([unit(1, "e1")], [unit(3, "e3")], kills=100, deaths=0)
    assert reward_terms(before, hidden, 100, 400).kills == 0.0
    assert reward_terms(before, killed, 100, 400).kills == pytest.approx(
        0.25
    )  # a quarter of the enemy's army
    lost = observe([], [unit(3, "e3"), unit(4, "e1")], kills=0, deaths=100)
    assert reward_terms(before, lost, 100, 400).losses == pytest.approx(1.0)  # all of ours


def test_without_the_servers_counts_units_that_vanished_count_as_killed():
    before = observe([unit(1, "e1"), unit(2, "1tnk")], [unit(3, "e3"), unit(4, "e1")])
    after = observe([unit(1, "e1")], [unit(3, "e3")])
    terms = reward_terms(before, after, 800, 400)
    assert (terms.kills, terms.losses) == (pytest.approx(0.25), pytest.approx(700 / 800))
    # one side of the step missing its count is enough to fall back
    half = reward_terms(observe(enemy=[unit(4, "e1")], kills=0), observe(), 100, 100)
    assert half.kills == pytest.approx(1.0)


def test_a_unit_without_a_cost_counts_nothing_and_an_army_must_have_one():
    assert unit_cost("harv") == 0 and unit_cost("2tnk") == 850
    harvester = reward_terms(observe([unit(1, "harv")]), observe([unit(1, "harv", 0.1)]), 100, 100)
    assert harvester.damage_taken == 0
    assert army_scale(["e1", "e3", "harv"]) == 400.0
    with pytest.raises(ValueError, match="none of our units has a cost"):
        army_scale(["harv", "mcv"])
    with pytest.raises(ValueError, match="none of the enemy's units has a cost"):
        army_scale([], side="the enemy's")


def test_terms_add_up_and_weigh():
    total = RewardTerms(0.5, 0.25, 1.0, 0.5) + RewardTerms(0.1, 0.0, 0.0, 0.5)
    assert total == RewardTerms(0.6, 0.25, 1.0, 1.0)
    assert total.reward(RewardWeights(damage=2, kill=3)) == pytest.approx(2 * 0.35 + 3 * 0.0)


# ---- the environment


def test_a_battle_at_the_step_limit_is_a_draw_with_its_bonus_on_the_last_step():
    env = BattleEnv(FakeGame(), max_steps=5, weights=RewardWeights(draw=-2.0))
    env.reset(small_battle(0, enemy_control=EnemyControl.HOLD))
    steps = [env.step([]) for _ in range(5)]
    assert [s.done for s in steps] == [False] * 4 + [True]
    assert [s.outcome for s in steps] == [None] * 4 + ["draw"]
    assert steps[-1].reward == pytest.approx(steps[-1].terms.reward(env.weights) - 2.0)
    with pytest.raises(RuntimeError, match=r"the battle is over \(draw\): reset\(\) first"):
        env.step([])
    env.reset(small_battle(0, enemy_control=EnemyControl.HOLD))  # a reset starts over
    assert not env.done and env.steps == 0 and not env.step([]).done


def test_stepping_before_reset_and_a_step_limit_below_one_are_errors():
    with pytest.raises(RuntimeError, match="before reset"):
        BattleEnv(FakeGame(), 5, WEIGHTS).step([])
    with pytest.raises(ValueError, match="at least 1"):
        BattleEnv(FakeGame(), 0, WEIGHTS)


def test_the_server_decides_win_and_lose_and_the_bonus_comes_once():
    env = BattleEnv(FakeGame(), max_steps=500, weights=WEIGHTS)
    agent = AttackNearest()
    for seed in range(8):
        observation = env.reset(small_battle(seed))
        steps = []
        while not env.done:
            steps.append(env.step(list(agent.act(observation, agent.make_memory()).commands)))
            observation = steps[-1].observation
        assert steps[-1].outcome in ("win", "lose")
        assert steps[-1].observation.result is Result(steps[-1].outcome)
        assert all(s.outcome is None and not s.done for s in steps[:-1])
        dense = sum(s.terms.reward(WEIGHTS) for s in steps)
        assert sum(s.reward for s in steps) == pytest.approx(dense + WEIGHTS.end(steps[-1].outcome))


def test_the_summary_adds_up():
    env = BattleEnv(FakeGame(), 500, WEIGHTS)
    outcomes = set()
    for seed in range(10):
        battle = small_battle(seed)
        s = play_battle(env, battle, AttackNearest(), CommandsCodec())
        outcomes.add(s.outcome)
        own_cost = sum(unit_cost(spec.type) for spec in battle.own)
        enemy_cost = sum(unit_cost(spec.type) for spec in battle.enemy)
        assert s.reward == pytest.approx(
            s.damage_dealt - s.damage_taken + s.kills - s.losses + WEIGHTS.end(s.outcome)
        )
        assert s.own_units == len(battle.own) and s.own_units_lost == s.own_units - s.own_units_left
        assert s.own_cost_lost == round(s.losses * own_cost)
        assert s.enemy_cost_killed == round(s.kills * enemy_cost)
        if s.outcome == "win":  # every enemy killed: the whole of its army, whatever its size
            assert s.enemy_cost_killed == enemy_cost and s.kills == pytest.approx(1.0)
        if s.outcome == "lose":
            assert s.own_cost_lost == own_cost and s.losses == pytest.approx(1.0) and s.own_units_left == 0
            assert s.own_health_left == 0.0
        assert 0.0 <= s.own_health_left <= 1.0
        assert s.server_reward is None and s.invalid_actions == 0  # the fake game sends no reward
        assert s.to_dict()["outcome"] == s.outcome
    assert outcomes == {"win", "lose"}


def test_refused_orders_count_as_invalid_actions():
    env = BattleEnv(FakeGame(), 3, WEIGHTS)
    s = play_battle(env, small_battle(0, enemy_control=EnemyControl.HOLD), OrdersTheEnemy(), CommandsCodec())
    assert s.outcome == "draw" and s.invalid_actions == 3


def test_play_battle_reports_every_step_like_the_runner():
    seen = []
    env = BattleEnv(FakeGame(), 3, WEIGHTS)
    play_battle(
        env,
        small_battle(0, enemy_control=EnemyControl.HOLD),
        Idle(),
        CommandsCodec(),
        on_step=lambda step, before, commands, after: seen.append((step, before.tick, commands, after.tick)),
    )
    assert seen == [(1, 0, [], 10), (2, 10, [], 20), (3, 20, [], 30)]


def test_play_battle_gives_each_steps_reward_to_on_battle_step():
    seen = []
    env = BattleEnv(FakeGame(), 3, WEIGHTS)
    summary = play_battle(
        env,
        small_battle(0, enemy_control=EnemyControl.HOLD),
        Idle(),
        CommandsCodec(),
        on_battle_step=seen.append,
    )
    assert [step.observation.tick for step in seen] == [10, 20, 30]
    assert [step.done for step in seen] == [False, False, True] and seen[-1].outcome == "draw"
    assert round(sum(step.reward for step in seen), 6) == summary.reward


def test_rewards_rank_wins_above_draws_above_losses_on_the_fake_game():
    env = BattleEnv(FakeGame(), 500, WEIGHTS)
    played = [play_battle(env, small_battle(seed), AttackNearest(), CommandsCodec()) for seed in range(20)]
    short = BattleEnv(FakeGame(), 20, WEIGHTS)
    played += [
        play_battle(
            short, small_battle(seed, enemy_control=EnemyControl.HOLD, fog=True), Idle(), CommandsCodec()
        )
        for seed in range(5)
    ]
    by = {o: [s.reward for s in played if s.outcome == o] for o in ("win", "draw", "lose")}
    assert all(by.values()), {o: len(r) for o, r in by.items()}
    assert min(by["win"]) > max(by["draw"]) and min(by["draw"]) > max(by["lose"])


def test_a_win_that_loses_less_scores_more():
    """margin of victory: the same enemy beaten, with less of our army lost or damaged"""
    start = observe([unit(1, "e1"), unit(2, "e1")], [unit(3, "e3")], kills=0, deaths=0)
    clean = observe([unit(1, "e1"), unit(2, "e1")], [], kills=300, deaths=0, done=True, result=Result.WIN)
    close = observe([unit(1, "e1", 0.2)], [], kills=300, deaths=100, done=True, result=Result.WIN)
    big = step_reward(start, clean, WEIGHTS, 200, 300) + WEIGHTS.win
    narrow = step_reward(start, close, WEIGHTS, 200, 300) + WEIGHTS.win
    assert big == pytest.approx(11.0) and narrow == pytest.approx(11.0 - 0.8 * 100 / 200 - 100 / 200)
    assert big > narrow > WEIGHTS.draw


def test_health_left_is_the_surviving_armys_health_times_cost():
    end = observe([unit(1, "1tnk", 0.5), unit(2, "e1", 1.0)])
    assert health_left(end, own_scale=900) == pytest.approx((0.5 * 700 + 100) / 900)
    assert health_left(observe(), own_scale=900) == 0.0


def test_a_win_that_keeps_every_unit_badly_hurt_scores_below_one_that_loses_a_little():
    """the live case that units lost alone misjudged: health left, not units lost, measures the margin"""
    start = observe([unit(1, "e1"), unit(2, "e1"), unit(3, "e3")], [unit(4, "e3")], kills=0, deaths=0)
    hurt = observe([unit(1, "e1", 0.3), unit(2, "e1", 0.3), unit(3, "e3", 0.3)], [], 300, 0, True, Result.WIN)
    lost_one = observe([unit(2, "e1"), unit(3, "e3")], [], 300, 100, True, Result.WIN)
    hurt_reward = step_reward(start, hurt, WEIGHTS, 500, 300) + WEIGHTS.win
    lost_one_reward = step_reward(start, lost_one, WEIGHTS, 500, 300) + WEIGHTS.win
    assert health_left(hurt, 500) == pytest.approx(0.3) and health_left(lost_one, 500) == pytest.approx(0.8)
    assert hurt_reward == pytest.approx(10.3) and lost_one_reward == pytest.approx(10.8)


def test_summarize_counts_outcomes_and_units_lost_per_win():
    env = BattleEnv(FakeGame(), 500, WEIGHTS)
    played = [play_battle(env, small_battle(seed), AttackNearest(), CommandsCodec()) for seed in range(10)]
    played.append(play_battle(BattleEnv(FakeGame(), 2, WEIGHTS), small_battle(0), Idle(), CommandsCodec()))
    totals = summarize(played)
    wins = [s for s in played if s.outcome == "win"]
    assert totals["battles"] == 11 and totals["draw"] == 1
    assert totals["win"] + totals["draw"] + totals["lose"] == 11
    assert totals["units_lost_per_win"] == pytest.approx(
        sum(s.own_units_lost for s in wins) / len(wins), abs=1e-3
    )
    assert summarize([]) == {
        "battles": 0, "win": 0, "draw": 0, "lose": 0, "units_lost_per_win": None, "mean_reward": None,
        "invalid_actions": 0,
    }  # fmt: skip


def test_play_battle_and_run_episode_pass_their_seed_to_the_game():
    from openra_agent.core.runner import run_episode

    class SeedRecorder(FakeGame):
        def __init__(self) -> None:
            super().__init__()
            self.seeds: list[int | None] = []

        def reset(self, scenario, seed=None):
            self.seeds.append(seed)
            return super().reset(scenario, seed)

    game = SeedRecorder()
    play_battle(BattleEnv(game, 2, WEIGHTS), small_battle(0), Idle(), CommandsCodec(), seed=7)
    play_battle(BattleEnv(game, 2, WEIGHTS), small_battle(0), Idle(), CommandsCodec())
    run_episode(game, small_battle(0), Idle(), CommandsCodec(), max_steps=2, seed=9)
    assert game.seeds == [7, None, 9]


def test_a_game_over_at_reset_still_scores_its_outcome():
    class OverAtOnce(FakeGame):
        def reset(self, scenario, seed=None):
            first = super().reset(scenario, seed)
            return Observation(first.tick, 32, 24, (), first.enemy_units, True, Result.LOSE, 0, 0)

    s = play_battle(BattleEnv(OverAtOnce(), 10, WEIGHTS), small_battle(0), Idle(), CommandsCodec())
    assert (s.outcome, s.steps, s.reward) == ("lose", 0, -10.0)


def test_a_finished_game_without_a_result_is_a_draw():
    class NoResult(FakeGame):
        def step(self, commands):
            after = super().step(commands)
            return Observation(after.tick, 32, 24, after.own_units, after.enemy_units, True, None, 0, 0)

    env = BattleEnv(NoResult(), 10, WEIGHTS)
    env.reset(small_battle(0, enemy_control=EnemyControl.HOLD))
    assert env.step([]).outcome == "draw"


def test_an_army_without_a_cost_cant_be_scaled():
    for own, enemy, whose in [("harv", "e1", "our"), ("e1", "mcv", "the enemy's")]:
        battle = Scenario("t", 20, 12, [UnitSpec(own, 3, 5)], [UnitSpec(enemy, 15, 5)])
        with pytest.raises(ValueError, match=f"none of {whose} units has a cost"):
            BattleEnv(FakeGame(), 10, WEIGHTS).reset(battle)


# ---- the live client's part, against a stand-in connection


def test_the_live_client_reports_the_servers_kill_costs_and_reward():
    first = raw(10, [TANK]).model_copy(
        update={"military": MilitaryInfo(kills_cost=300, deaths_cost=700), "reward": 1.5}
    )
    obs = client_with(StandIn([raw(0), first])).reset(small_battle(0))
    assert (obs.kills_cost, obs.deaths_cost, obs.server_reward) == (300, 700, 1.5)


def test_the_live_client_reports_no_server_reward_when_none_is_sent():
    obs = client_with(StandIn([raw(0), raw(10, [TANK])])).reset(small_battle(0))
    assert (obs.kills_cost, obs.deaths_cost, obs.server_reward) == (0, 0, None)
