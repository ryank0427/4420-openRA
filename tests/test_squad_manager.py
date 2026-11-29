"""The squad manager: one policy for every squad, each squad's view and memory, and one merged action per step."""

import dataclasses

import pytest
from fake_game import FakeGame

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import MAX_SQUAD_SIZE, EnemyControl, Scenario, TreeSpec, UnitSpec
from openra_agent.battle.terrain import Terrain
from openra_agent.core.interfaces import Agent, CommandsAction, CommandsCodec, LayerAction, Memory
from openra_agent.core.runner import run_episode
from openra_agent.core.types import Command, Observation, Unit, Verb
from openra_agent.squads.action import LabelledAction, SquadAction, SquadVerb
from openra_agent.squads.manager import SquadManager, SquadMemory, SquadStep, squad_view
from openra_agent.squads.objectives import Objective, ObjectiveKind
from openra_agent.squads.observation import RememberedEnemy, SquadObservation
from openra_agent.squads.tracker import ENEMY_SLOTS, SquadTracker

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
    run_episode(FakeGame(), two_squads(), agent, CommandsCodec(), max_steps=1)
    assert agent.calls == ["reset", "start_battle two_squads", "make_memory"]


def test_play_battle_calls_start_battle_after_reset_and_before_make_memory():
    agent = Calls()
    play_battle(BattleEnv(FakeGame(), 1, WEIGHTS), two_squads(), agent, CommandsCodec())
    assert agent.calls == ["reset", "start_battle two_squads", "make_memory"]


def test_start_battle_does_nothing_by_default():
    assert AttackNearest().start_battle(two_squads()) is None


# ---- a battle with two squads


def test_each_squad_sees_and_orders_only_its_own_units():
    agent = Recording()
    manager = SquadManager(agent)
    summary = play_battle(BattleEnv(FakeGame(), 500, WEIGHTS), two_squads(), manager, CommandsCodec())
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
        on_step=lambda step, before, commands, after: steps.append({c.actor_id for c in commands}),
    )
    assert steps[0] == SQUAD_UNITS[0] | SQUAD_UNITS[1]  # every unit idle at first: both squads order at once


def test_one_agent_serves_every_squad_with_a_memory_each():
    agent = Recording()
    manager = SquadManager(agent)
    run_episode(FakeGame(), two_squads(), manager, CommandsCodec(), max_steps=3)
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


def test_squad_agents_return_a_squad_action_a_labelled_action_or_commands():
    class Other(Agent):
        def act(self, state, memory):
            return LayerAction()

    manager, memory, state = started(Other(), [0])
    with pytest.raises(
        TypeError, match="return a SquadAction, a LabelledAction or a CommandsAction, not LayerAction"
    ):
        manager.act(state, memory)


# ---- squad actions (4.3) and each squad's reported step (C4)


class Plays(Agent):
    """returns the same action whatever it sees, recording each view"""

    def __init__(self, action: LayerAction) -> None:
        self.action = action
        self.views: list[SquadObservation] = []

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        assert isinstance(state, SquadObservation)
        self.views.append(state)
        return self.action


def test_the_manager_plays_squad_actions_through_the_codec():
    manager, memory, state = started(Plays(SquadAction(SquadVerb.STOP, unit=1)), [0, 0, 1, 1])
    assert manager.act(state, memory) == CommandsAction((Command(Verb.STOP, 2), Command(Verb.STOP, 4)))
    assert manager.dropped == []


def test_an_attack_on_a_remembered_enemy_is_played_as_an_attack_move_to_its_last_cell():
    manager, memory, _ = started(Plays(SquadAction(SquadVerb.ATTACK, target=0)), [0])
    memory.update(observe([unit(1, 3, 1)], [unit(20, 12, 4)]))
    state = observe([unit(1, 3, 1)])  # the enemy left sight
    memory.update(state)
    assert manager.act(state, memory).commands == (Command(Verb.ATTACK_MOVE, 1, target_x=12, target_y=4),)


def test_a_bad_squad_action_is_a_clear_error():
    manager, memory, state = started(Plays(SquadAction(SquadVerb.STOP, unit=7)), [0])
    with pytest.raises(ValueError, match="unit 7 must be ALL_UNITS"):
        manager.act(state, memory)


def test_each_squads_step_is_reported_with_its_view_action_label_and_commands():
    steps: list[SquadStep] = []
    clean, noisy = SquadAction(SquadVerb.STOP), SquadAction(SquadVerb.MOVE, x=0.0, y=0.0)
    agent = Plays(LabelledAction(noisy, clean))
    manager, memory, state = started(agent, [0, 1])
    manager.on_squad_action = steps.append
    action = manager.act(state, memory)
    assert [step.squad for step in steps] == [0, 1]
    assert all(
        step.action == noisy and step.label == clean for step in steps
    )  # noise is played, not its label
    assert [step.view for step in steps] == agent.views
    assert sum((step.commands for step in steps), ()) == action.commands
    assert steps[0].commands == (Command(Verb.MOVE, 1, target_x=1, target_y=1),)


def test_a_plain_actions_label_is_itself_and_a_no_op_is_reported_too():
    steps: list[SquadStep] = []
    no_op = SquadAction()
    manager = SquadManager(Plays(no_op), on_squad_action=steps.append)
    run_episode(FakeGame(), two_squads(), manager, CommandsCodec(), max_steps=3)
    assert len(steps) == 2 * 3 and all(
        s.action is no_op and s.label is no_op and s.commands == () for s in steps
    )


def test_commands_reported_for_a_commands_action_are_only_the_kept_ones():
    steps: list[SquadStep] = []
    manager, memory, state = started(Orders(Command(Verb.STOP, 1), Command(Verb.STOP, 2)), [0, 1])
    manager.on_squad_action = steps.append
    manager.act(state, memory)
    assert [step.commands for step in steps] == [(Command(Verb.STOP, 1),), (Command(Verb.STOP, 2),)]


# ---- objectives (C5)


def test_each_squads_view_has_its_scenario_objective_and_terrain():
    attack, scout = Objective(ObjectiveKind.ATTACK, 30, 5), Objective(ObjectiveKind.SCOUT)
    battle = dataclasses.replace(
        scenario([0, 1]), objectives=[attack, scout], trees=[TreeSpec("t08", 20, 20)]
    )
    manager = SquadManager(Recording())
    manager.start_battle(battle)
    memory = manager.make_memory()
    memory.update(observe([unit(1, 3, 1), unit(2, 3, 2)]))
    assert memory.views[0].objective == attack and memory.views[1].objective == scout
    assert memory.views[0].terrain == Terrain((TreeSpec("t08", 20, 20),), ())


def test_a_squad_with_no_objective_given_attacks_with_no_position():
    _, memory, _ = started(Recording(), [0, 1])
    assert {view.objective for view in memory.views.values()} == {Objective(ObjectiveKind.ATTACK)}


def test_a_captain_can_change_a_squads_objective_and_a_new_squad_gets_the_default():
    _, memory, state = started(Recording(), [0, 0, 0])
    hold = Objective(ObjectiveKind.DEFEND, 10, 10)
    memory.set_objective(0, hold)
    memory.update(state)
    assert memory.views[0].objective == hold
    new = memory.tracker.split(0, [3])
    memory.update(state)
    assert (
        memory.views[new].objective == Objective(ObjectiveKind.ATTACK) and memory.views[0].objective == hold
    )
    with pytest.raises(ValueError, match="there is no squad 9"):
        memory.set_objective(9, hold)
    with pytest.raises(TypeError, match="must be an Objective"):
        memory.set_objective(0, "attack")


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


def test_view_slots_line_up_with_the_trackers_slots_after_a_death():
    tracker = SquadTracker(scenario([0, 0, 0]))
    tracker.update(observe([unit(1, 3, 1), unit(2, 3, 2), unit(3, 3, 3)]))
    state = observe([unit(2, 3, 2), unit(3, 3, 3)])  # slot 0's unit died
    tracker.update(state)
    view = squad_view(tracker, state, 0)
    assert [u.actor_id if u else None for u in view.own_slots] == [None, 2, 3, None, None]
    assert [u.actor_id for u in view.own_units] == [2, 3]
    assert (
        len(view.own_slots) == MAX_SQUAD_SIZE and len(view.enemy_slots) == len(view.remembered) == ENEMY_SLOTS
    )


def test_an_enemy_out_of_sight_moves_from_its_slot_to_remembered_until_forgotten_or_seen():
    tracker = SquadTracker(scenario([0]), forget_after=3)
    first = unit(20, 9, 5)
    tracker.update(observe([unit(1)], [first, unit(21, 10, 5)]))
    view = squad_view(tracker, observe([unit(1)], [first, unit(21, 10, 5)]), 0)
    assert [u.actor_id if u else None for u in view.enemy_slots][:2] == [20, 21] and set(view.remembered) == {
        None
    }
    for steps_ago in (1, 2):
        state = observe([unit(1)], [unit(21, 10, 5)])
        tracker.update(state)
        view = squad_view(tracker, state, 0)
        assert view.enemy_slots[0] is None and view.remembered[0] == RememberedEnemy(first, steps_ago)
        assert view.enemy_slots[1] is not None and view.remembered[1] is None  # never both
    state = observe([unit(1)], [unit(21, 10, 5)])
    tracker.update(state)
    assert squad_view(tracker, state, 0).remembered[0] is None  # forgotten after 3 steps unseen
    back = observe([unit(1)], [unit(20, 11, 5), unit(21, 10, 5)])
    tracker.update(back)
    assert squad_view(tracker, back, 0).remembered == (None,) * ENEMY_SLOTS


def test_a_known_dead_enemy_is_not_remembered():
    tracker = SquadTracker(scenario([0]))
    tracker.update(observe([unit(1)], [unit(20, 9, 5), unit(21, 10, 5, "1tnk")]))
    state = Observation(11, 40, 30, (unit(1),), (unit(20, 9, 5),), kills_cost=700, deaths_cost=0)
    tracker.update(state)
    view = squad_view(tracker, state, 0)
    assert view.remembered == (None,) * ENEMY_SLOTS and [u.actor_id for u in view.enemy_units] == [20]


def test_the_view_keeps_the_games_fields():
    _, memory, _ = started(Recording(), [0])
    view = memory.views[0]
    assert isinstance(view, SquadObservation) and view.squad == 0
    assert (view.tick, view.map_width, view.map_height, view.kills_cost) == (10, 40, 30, 0)


def test_squads_views_hold_only_their_own_units():
    _, memory, _ = started(Recording(), [0, 1, 0, 1, 1])
    assert {s: [u.actor_id for u in v.own_units] for s, v in memory.views.items()} == {
        0: [1, 3],
        1: [2, 4, 5],
    }


# ---- skipping repeated orders (C19)


class Script(Agent):
    """plays the given actions one per step"""

    def __init__(self, *actions: LayerAction) -> None:
        self.actions = list(actions)

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        return self.actions.pop(0)


def busy(actor_id: int, x: int = 5, y: int = 5, idle: bool = False) -> Unit:
    return Unit(actor_id, "e1", x, y, 1.0, 5.0, idle)


def sent(agent: Agent, steps: list[list[Unit]], skip_repeats: bool = True) -> list[tuple[Command, ...]]:
    """the commands each step sends, with our units in squad 0 and an enemy in sight"""
    manager = SquadManager(agent, skip_repeats=skip_repeats)
    manager.reset()
    manager.start_battle(scenario([0] * len(steps[0])))
    memory = manager.make_memory()
    out = []
    for own in steps:
        state = observe(own, [unit(20, 12, 4)])
        memory.update(state)
        out.append(manager.act(state, memory).commands)
    return out


ATTACK = SquadAction(SquadVerb.ATTACK, target=0)


def test_with_skip_repeats_a_standing_order_is_sent_once():
    steps = [[busy(1, 3, 1), busy(2, 3, 2)]] * 3
    assert [len(c) for c in sent(Script(ATTACK, ATTACK, ATTACK), steps)] == [2, 0, 0]
    assert [len(c) for c in sent(Script(ATTACK, ATTACK, ATTACK), steps, skip_repeats=False)] == [2, 2, 2]


def test_an_idle_unit_gets_the_standing_order_again():
    steps = [[busy(1, 3, 1), busy(2, 3, 2)], [busy(1, 3, 1), busy(2, 3, 2, idle=True)]]
    assert [len(c) for c in sent(Script(ATTACK, ATTACK), steps)] == [2, 2]
    one = SquadAction(SquadVerb.ATTACK, unit=0, target=0)
    assert [len(c) for c in sent(Script(one, one), steps)] == [1, 0]  # slot 1's idle unit isn't ordered


def test_a_move_to_another_cell_is_a_new_order_but_a_tiny_change_isnt():
    steps = [[busy(1, 3, 1)]] * 3
    move = SquadAction(SquadVerb.MOVE, x=0.5, y=0.5)
    nudged = SquadAction(SquadVerb.MOVE, x=0.5 + 1e-4, y=0.5)  # the same cell on a 40 x 30 map
    elsewhere = SquadAction(SquadVerb.MOVE, x=0.9, y=0.5)
    assert [len(c) for c in sent(Script(move, nudged, elsewhere), steps)] == [1, 0, 1]


def test_an_attacks_unused_x_and_y_dont_make_it_a_new_order():
    steps = [[busy(1, 3, 1)]] * 2
    assert [len(c) for c in sent(Script(ATTACK, SquadAction(SquadVerb.ATTACK, target=0, x=0.1)), steps)] == [
        1,
        0,
    ]


def test_a_no_op_or_another_order_in_between_ends_the_skip_only_if_it_was_sent():
    steps = [[busy(1, 3, 1)]] * 4
    stop = SquadAction(SquadVerb.STOP)
    assert [len(c) for c in sent(Script(ATTACK, SquadAction(), ATTACK, stop), steps)] == [1, 0, 0, 1]
    assert [len(c) for c in sent(Script(ATTACK, stop, ATTACK, ATTACK), steps)] == [1, 1, 1, 0]
