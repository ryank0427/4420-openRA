import pytest
from fake_game import FakeGame

from openra_agent.agents.random import RandomAgent
from openra_agent.battle.examples import small_battle
from openra_agent.battle.scenario import EnemyControl
from openra_agent.core.interfaces import Agent, CommandsAction, CommandsCodec, LayerAction, Memory
from openra_agent.core.runner import run_episode
from openra_agent.core.types import Command, Observation, Verb


def play(seed: int, agent) -> tuple:
    """One battle, alternating fog and enemy behaviour by seed."""
    battle = small_battle(seed, fog=seed % 2 == 0, enemy_control=list(EnemyControl)[seed % 2])
    summary = run_episode(FakeGame(), battle, agent, CommandsCodec(), max_steps=500)
    return summary.outcome, summary.steps, summary.ticks, summary.own_units_left


def test_the_random_agent_plays_battles_end_to_end():
    results = [play(seed, RandomAgent(seed)) for seed in range(20)]
    assert all(
        outcome in ("win", "lose", "truncated") and 0 < steps <= 500 for outcome, steps, _, _ in results
    )
    assert {"win", "lose"} <= {outcome for outcome, _, _, _ in results}  # both results are reachable


def test_a_seeded_battle_repeats_exactly():
    assert [play(seed, RandomAgent(1)) for seed in range(5)] == [
        play(seed, RandomAgent(1)) for seed in range(5)
    ]


class Recorder(Agent):
    """An agent that records what it was given, and never orders anything."""

    def __init__(self) -> None:
        self.resets = 0
        self.memory = MemoryLog()
        self.states: list[Observation] = []

    def reset(self) -> None:
        self.resets += 1

    def make_memory(self) -> Memory:
        self.memory = MemoryLog()
        return self.memory

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        assert memory is self.memory and memory.seen[-1] is state  # memory is updated before each decision
        self.states.append(state)
        return CommandsAction()


class MemoryLog(Memory):
    def __init__(self) -> None:
        self.seen: list[Observation] = []

    def update(self, observation: Observation) -> None:
        self.seen.append(observation)


def test_the_runner_resets_the_agent_and_feeds_its_memory():
    agent = Recorder()
    summary = run_episode(
        FakeGame(),
        small_battle(0, enemy_control=EnemyControl.HOLD),
        agent,
        CommandsCodec(),
        max_steps=7,
    )
    assert agent.resets == 1
    assert len(agent.states) == len(agent.memory.seen) == 7
    assert [s.tick for s in agent.states] == [0, 10, 20, 30, 40, 50, 60]
    assert summary.outcome == "truncated" and summary.steps == 7 and summary.ticks == 70


def test_the_runner_reports_every_step_with_the_states_either_side():
    seen = []
    run_episode(
        FakeGame(),
        small_battle(0, enemy_control=EnemyControl.HOLD),
        Recorder(),
        CommandsCodec(),
        max_steps=3,
        on_step=lambda step, before, commands, after: seen.append((step, before.tick, commands, after.tick)),
    )
    assert seen == [(1, 0, [], 10), (2, 10, [], 20), (3, 20, [], 30)]


def test_commands_codec_passes_commands_through():
    command = Command(Verb.STOP, 1)
    state = FakeGame().reset(small_battle(0))
    assert CommandsCodec().to_commands(CommandsAction((command,)), state) == [command]
    with pytest.raises(TypeError):
        CommandsCodec().to_commands(LayerAction(), state)


def test_the_random_agent_gives_only_valid_orders():
    game = FakeGame()
    obs = game.reset(small_battle(0, fog=True, enemy_control=EnemyControl.HOLD))
    agent = RandomAgent(0)
    while not obs.done:
        action = agent.act(obs, Memory())
        own_ids = {u.actor_id for u in obs.own_units}
        assert all(c.actor_id in own_ids for c in action.commands)
        assert all(c.verb in (Verb.MOVE, Verb.ATTACK_MOVE, Verb.ATTACK, Verb.STOP) for c in action.commands)
        obs = game.step(list(action.commands))
        assert obs.tick <= 5000, "the random agent should finish a hold battle"
    assert game.rejected == []


def test_the_fake_game_steps_the_ticks_it_was_made_with():
    game = FakeGame(ticks_per_step=7)
    start = game.reset(small_battle(0, enemy_control=EnemyControl.HOLD))
    assert game.step([]).tick - start.tick == 7 and game.ticks_per_step == 7
    with pytest.raises(ValueError, match="ticks_per_step must be 1-5000, got 0"):
        FakeGame(ticks_per_step=0)
