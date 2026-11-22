"""The squad manager: one policy for every squad, each squad's view and memory, and one merged action per step."""

import pytest
from fake_game import FakeGame

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.core.interfaces import Agent, CommandsAction, CommandsCodec, LayerAction, Memory
from openra_agent.core.runner import run_episode
from openra_agent.core.types import Command, Observation, Unit, Verb
from openra_agent.squads.manager import SquadManager, SquadMemory, squad_view
from openra_agent.squads.tracker import SquadTracker

WEIGHTS = RewardWeights()


def unit(actor_id: int, x: int = 5, y: int = 5, unit_type: str = "e1") -> Unit:
    return Unit(actor_id, unit_type, x, y, 1.0, 5.0, True)


def observe(own=(), enemy=()) -> Observation:
    return Observation(10, 40, 30, tuple(own), tuple(enemy), kills_cost=0, deaths_cost=0)


def scenario(squads: list[int]) -> Scenario:
    own = [UnitSpec("e1", 3, 1 + i, squad=s) for i, s in enumerate(squads)]
    return Scenario("t", 40, 30, own, [UnitSpec("e1", 30, 5)])


def two_squads() -> Scenario:
    """4 units in squad 0 at the top, 3 in squad 1 at the bottom; on FakeGame our units are ids 1-7"""
    own = [UnitSpec("e1", 3, y, squad=0) for y in range(3, 7)]
    own += [UnitSpec("e1", 3, 20, squad=1), UnitSpec("e3", 3, 21, squad=1), UnitSpec("1tnk", 3, 22, squad=1)]
    enemy = [UnitSpec("e1", 30, y, squad=y // 10) for y in (4, 5, 6, 19, 20, 21)]
    return Scenario("two_squads", 40, 30, own, enemy, EnemyControl.HUNT)


SQUAD_UNITS = ({1, 2, 3, 4}, {5, 6, 7})


class Recording(Agent):
    """AttackNearest, recording each call: the memory it was given, the units it saw and the units it ordered"""

    def __init__(self) -> None:
        self.inner = AttackNearest()
        self.calls: list[tuple[Memory, list[int], set[int]]] = []
        self.memories_made = 0
        self.resets = 0
        self.started: list[str] = []

    def reset(self) -> None:
        self.resets += 1

    def start_battle(self, scenario: Scenario) -> None:
        self.started.append(scenario.name)

    def make_memory(self) -> Memory:
        self.memories_made += 1
        return Memory()

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        action = self.inner.act(state, memory)
        self.calls.append(
            (memory, [u.actor_id for u in state.own_units], {c.actor_id for c in action.commands})
        )
        return action


def by_memory(agent: Recording) -> list[list[tuple[list[int], set[int]]]]:
    """the agent's calls grouped by the memory it was given, in the order each memory was first used"""
    groups: dict[int, list[tuple[list[int], set[int]]]] = {}
    for memory, saw, ordered in agent.calls:
        groups.setdefault(id(memory), []).append((saw, ordered))
    return list(groups.values())


# ---- start_battle


class Calls(Agent):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def reset(self) -> None:
        self.calls.append("reset")

    def start_battle(self, scenario: Scenario) -> None:
        self.calls.append(f"start_battle {scenario.name}")

    def make_memory(self) -> Memory:
        self.calls.append("make_memory")
        return Memory()

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        return CommandsAction()


def test_run_episode_calls_start_battle_after_reset_and_before_make_memory():
    agent = Calls()
    run_episode(FakeGame(), two_squads(), agent, CommandsCodec(), max_steps=1, ticks_per_step=10)
    assert agent.calls == ["reset", "start_battle two_squads", "make_memory"]


def test_play_battle_calls_start_battle_after_reset_and_before_make_memory():
    agent = Calls()
    play_battle(BattleEnv(FakeGame(), 1, 10, WEIGHTS), two_squads(), agent, CommandsCodec())
    assert agent.calls == ["reset", "start_battle two_squads", "make_memory"]


def test_start_battle_does_nothing_by_default():
    assert AttackNearest().start_battle(two_squads()) is None


# ---- a battle with two squads


def test_each_squad_sees_and_orders_only_its_own_units():
    agent = Recording()
    manager = SquadManager(agent)
    summary = play_battle(BattleEnv(FakeGame(), 500, 10, WEIGHTS), two_squads(), manager, CommandsCodec())
    squads = by_memory(agent)
    assert len(squads) == 2  # one memory per squad
    for calls, members in zip(squads, SQUAD_UNITS, strict=True):
        assert set(calls[0][0]) == members  # its first view is exactly its scenario squad
        assert all(set(saw) <= members and ordered <= set(saw) for saw, ordered in calls)
        assert any(ordered for _, ordered in calls)  # every squad gave orders
    assert manager.dropped == [] and summary.invalid_actions == 0 and summary.outcome in ("win", "lose")


def test_both_squads_orders_reach_the_game_in_the_same_step():
    steps: list[set[int]] = []
    battle = two_squads()
    run_episode(
        FakeGame(),
        battle,
        SquadManager(AttackNearest()),
        CommandsCodec(),
        max_steps=5,
        ticks_per_step=10,
        on_step=lambda step, before, commands, after: steps.append({c.actor_id for c in commands}),
    )
    assert steps[0] == SQUAD_UNITS[0] | SQUAD_UNITS[1]  # every unit idle at first: both squads order at once


def test_one_agent_serves_every_squad_with_a_memory_each():
    agent = Recording()
    manager = SquadManager(agent)
    run_episode(FakeGame(), two_squads(), manager, CommandsCodec(), max_steps=3, ticks_per_step=10)
    assert agent.resets == 1 and agent.started == ["two_squads"]  # passed on once per battle, not per squad
    assert agent.memories_made == 2 and len(by_memory(agent)) == 2
    assert len(agent.calls) == 2 * 3  # each squad once per step


def test_reset_clears_the_last_battles_dropped_orders():
    manager = SquadManager(Recording())
    manager.dropped.append((0, Command(Verb.STOP, 9)))
    manager.reset()
    assert manager.dropped == []


# ---- orders and squads


class Orders(Agent):
    """gives the same orders whatever it sees"""

    def __init__(self, *commands: Command) -> None:
        self.commands = commands

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        return CommandsAction(self.commands)


def started(agent: Agent, squads: list[int]) -> tuple[SquadManager, SquadMemory, Observation]:
    manager = SquadManager(agent)
    manager.reset()
    manager.start_battle(scenario(squads))
    memory = manager.make_memory()
    state = observe([unit(i + 1, 3, 1 + i) for i in range(len(squads))])
    memory.update(state)
    return manager, memory, state


def test_orders_for_another_squads_units_or_for_no_unit_are_dropped():
    surrender = Command(Verb.SURRENDER)
    manager, memory, state = started(
        Orders(*(Command(Verb.STOP, i) for i in (1, 2, 3)), surrender), [0, 0, 1]
    )
    action = manager.act(state, memory)
    assert sorted(c.actor_id for c in action.commands) == [1, 2, 3]  # each unit once, by its own squad
    assert sorted((squad, c.actor_id) for squad, c in manager.dropped if c.actor_id is not None) == [
        (0, 3),
        (1, 1),
        (1, 2),
    ]
    assert [(squad, c) for squad, c in manager.dropped if c.actor_id is None] == [
        (0, surrender),
        (1, surrender),
    ]


def test_a_split_gets_a_new_memory_and_a_gone_squad_takes_its_memory():
    agent = Recording()
    _, memory, _ = started(agent, [0, 0, 0, 1])
    first = memory.memories[0]
    assert sorted(memory.memories) == [0, 1] and agent.memories_made == 2
    new = memory.tracker.split(0, [3])
    memory.update(observe([unit(i, 3, i) for i in range(1, 4)]))  # unit 4, squad 1's only unit, died
    assert sorted(memory.memories) == [0, new] and agent.memories_made == 3
    assert memory.memories[0] is first


def test_without_start_battle_the_new_unit_rule_forms_the_squads():
    manager = SquadManager(Recording())
    memory = manager.make_memory()
    memory.update(observe([unit(i, 3, i) for i in range(1, 8)]))
    assert [memory.tracker.members(s) for s in memory.tracker.squads()] == [[1, 2, 3, 4, 5], [6, 7]]


def test_with_no_squads_left_there_are_no_orders():
    manager, memory, _ = started(Recording(), [0])
    state = observe([])
    memory.update(state)
    assert memory.tracker.squads() == [] and manager.act(state, memory) == CommandsAction()


def test_squad_agents_must_return_commands_for_now():
    class Other(Agent):
        def act(self, state, memory):
            return LayerAction()

    manager, memory, state = started(Other(), [0])
    with pytest.raises(TypeError, match="return CommandsAction for now, not LayerAction"):
        manager.act(state, memory)


def test_the_manager_needs_its_own_memory():
    with pytest.raises(TypeError, match="needs the SquadMemory its make_memory gave, not Memory"):
        SquadManager(Recording()).act(observe([unit(1)]), Memory())


def test_a_squads_view_lists_its_members_in_slot_order_and_its_slotted_enemies_first():
    tracker = SquadTracker(scenario([0, 0]))
    state = observe(
        [unit(2, 4, 4), unit(1, 3, 3)], [unit(20, 30, 1)] + [unit(21 + i, 10 + i, 3) for i in range(6)]
    )
    tracker.update(state)
    view = squad_view(tracker, state, 0)
    assert [u.actor_id for u in view.own_units] == [1, 2]
    assert [u.actor_id for u in view.enemy_units] == [*tracker.enemy_slots(0), 26, 20]  # slots, then the rest
    assert view.tick == state.tick and view.kills_cost == state.kills_cost


def test_a_slotted_enemy_out_of_sight_is_left_out_of_the_view():
    tracker = SquadTracker(scenario([0]))
    tracker.update(observe([unit(1)], [unit(20, 9, 5), unit(21, 10, 5)]))
    state = observe([unit(1)], [unit(21, 10, 5)])
    tracker.update(state)
    assert tracker.enemy_slots(0)[:2] == (20, 21)
    assert [u.actor_id for u in squad_view(tracker, state, 0).enemy_units] == [21]


def test_squads_views_hold_only_their_own_units():
    _, memory, _ = started(Recording(), [0, 1, 0, 1, 1])
    assert {s: [u.actor_id for u in v.own_units] for s, v in memory.views.items()} == {
        0: [1, 3],
        1: [2, 4, 5],
    }
