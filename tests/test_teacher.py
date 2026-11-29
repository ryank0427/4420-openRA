"""Step 6.2: the teacher decides one SquadAction per step from its squad's view, and plays through SquadManager."""

import math
import random

import pytest
from fake_game import FakeGame

from openra_agent.agents import make_agent
from openra_agent.agents.teacher import (
    ARRIVED,
    CHECKED,
    HURT,
    LINGER,
    PULL_BACK,
    REGROUP,
    STALLED,
    WAYPOINTS,
    Teacher,
    TeacherMemory,
    TeacherSettings,
    random_action,
)
from openra_agent.battle.env import BattleEnv, play_battle
from openra_agent.battle.presets import load_preset, preset_names
from openra_agent.battle.rewards import RewardWeights
from openra_agent.battle.scenario import MAX_SQUAD_SIZE
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.types import Observation, Unit
from openra_agent.eval.mixes import TRAINING_SEEDS, mix
from openra_agent.squads.action import ALL_UNITS, LabelledAction, SquadAction, SquadCodec, SquadVerb, to_cell
from openra_agent.squads.manager import SquadManager, SquadStep
from openra_agent.squads.objectives import DEFAULT_OBJECTIVE, Objective, ObjectiveKind
from openra_agent.squads.observation import RememberedEnemy, SquadObservation
from openra_agent.squads.tracker import ENEMY_SLOTS

W, H = 40, 30
NO_OP = SquadAction()


def unit(actor_id, x, y, hp=1.0, idle=False, unit_type="e1", attack_range=5.0) -> Unit:
    return Unit(actor_id, unit_type, x, y, hp, attack_range, idle)


def view(own=(), seen=(), remembered=(), objective=DEFAULT_OBJECTIVE, kills=0) -> SquadObservation:
    """own and seen are lists by slot (None for a free slot); remembered gives (slot, unit, steps ago)"""
    own_slots = tuple(own) + (None,) * (MAX_SQUAD_SIZE - len(own))
    enemy_slots = tuple(seen) + (None,) * (ENEMY_SLOTS - len(seen))
    memory: list[RememberedEnemy | None] = [None] * ENEMY_SLOTS
    for slot, enemy, steps in remembered:
        memory[slot] = RememberedEnemy(enemy, steps)
    return SquadObservation(
        1,
        W,
        H,
        tuple(u for u in own_slots if u),
        tuple(u for u in enemy_slots if u),
        kills_cost=kills,
        deaths_cost=0,
        own_slots=own_slots,
        enemy_slots=enemy_slots,
        remembered=tuple(memory),
        objective=objective,
    )


RULES = TeacherSettings(hurt=0.35, linger=0, regroup=0)  # each rule on its own: pulling back on, no lingering


class Squad:
    """a teacher and its memory, stepped one view at a time as the manager would"""

    def __init__(self, noise: float = 0.0, settings: TeacherSettings = RULES, standing_labels=False) -> None:
        """standing labels off: tests of what the teacher plays see a NO_OP as a NO_OP"""
        self.teacher = Teacher(noise=noise, settings=settings, standing_labels=standing_labels)
        self.memory = self.teacher.make_memory()

    def step(self, state: SquadObservation):
        self.memory.update(state)
        return self.teacher.act(state, self.memory)


def cell_of(action: SquadAction) -> tuple[int, int]:
    return to_cell(action.x, W), to_cell(action.y, H)


def squad(*cells, hp=1.0, idle=False):
    return [unit(1 + i, x, y, hp, idle) for i, (x, y) in enumerate(cells)]


# ---- focus fire


def test_every_unit_attacks_the_in_range_enemy_worth_least_hp_times_cost():
    tank, weak_rifle, far = (
        unit(20, 12, 10, 0.3, unit_type="1tnk"),
        unit(21, 13, 11, 0.5),
        unit(22, 30, 10, 0.1),
    )
    action = Squad().step(view(squad((10, 10), (10, 11)), [tank, weak_rifle, far]))
    assert action == SquadAction(
        SquadVerb.ATTACK, ALL_UNITS, target=1
    )  # 0.5 x 100 beats 0.3 x 700; 22 out of range


def test_with_nothing_in_range_the_nearest_enemy_is_attacked_then_a_better_one_once_in_range():
    team = Squad()
    assert team.step(view(squad((5, 5)), [unit(20, 30, 5), unit(21, 15, 5)])).target == 1
    assert (
        team.step(view(squad((5, 5)), [unit(20, 30, 5), unit(21, 15, 5)])) == NO_OP
    )  # unchanged: not sent again
    assert (
        team.step(view(squad((12, 5)), [unit(20, 16, 5, 0.2), unit(21, 15, 5)])).target == 0
    )  # both in range now


def test_the_focus_is_kept_while_in_sight_and_in_range():
    team = Squad()
    assert team.step(view(squad((10, 10)), [unit(20, 12, 10, 0.5)])).target == 0
    weaker = unit(21, 11, 10, 0.1)
    assert team.step(view(squad((10, 10)), [unit(20, 12, 10, 0.5), weaker])) == NO_OP  # 20 stays the focus
    assert team.step(view(squad((10, 10)), [None, weaker])).target == 1  # 20 left sight


def test_an_idle_unit_restarts_the_focus_order():
    team = Squad()
    enemy = [unit(20, 12, 10)]
    first = team.step(view(squad((10, 10), (10, 12)), enemy))
    assert team.step(view(squad((10, 10), (10, 12)), enemy)) == NO_OP
    assert team.step(view([unit(1, 10, 10), unit(2, 10, 12, idle=True)], enemy)) == first


# ---- pulling back


def test_a_badly_hurt_unit_under_fire_moves_away_from_the_nearest_enemy_once():
    team = Squad()
    enemy = [unit(20, 14, 10)]
    team.step(view(squad((10, 10), (10, 12)), enemy))
    hurt = [unit(1, 10, 10, hp=RULES.hurt - 0.05), unit(2, 10, 12)]
    action = team.step(view(hurt, enemy))
    assert action.verb is SquadVerb.MOVE and action.unit == 0
    x, y = cell_of(action)
    assert math.dist((x, y), (14, 10)) > math.dist((10, 10), (14, 10)) + 1 and 1 <= x and 1 <= y
    lower = [unit(1, x, y, hp=0.1), unit(2, 10, 12)]
    assert team.step(view(lower, enemy)).verb is not SquadVerb.MOVE  # only once


def test_a_unit_that_isnt_losing_health_or_isnt_badly_hurt_stays():
    enemy = [unit(20, 14, 10)]
    steady = Squad()
    steady.step(view([unit(1, 10, 10, hp=0.2)], enemy))
    assert steady.step(view([unit(1, 10, 10, hp=0.2, idle=True)], enemy)).verb is SquadVerb.ATTACK  # not hit
    grazed = Squad()
    grazed.step(view([unit(1, 10, 10, hp=0.9)], enemy))
    assert (
        grazed.step(view([unit(1, 10, 10, hp=RULES.hurt + 0.05)], enemy)).verb is not SquadVerb.MOVE
    )  # hit, not badly


def test_a_unit_with_nowhere_further_to_go_isnt_pulled_back():
    team = Squad()
    enemy = [unit(20, 5, 1)]
    team.step(view([unit(1, 1, 1)], enemy))  # in the corner, the enemy beside it along the edge
    assert team.step(view([unit(1, 1, 1, hp=0.1)], enemy)).verb is not SquadVerb.MOVE


def test_once_the_fight_ends_a_unit_can_be_pulled_back_again():
    team = Squad()
    enemy = [unit(20, 14, 10)]
    team.step(view(squad((10, 10)), enemy))
    assert team.step(view([unit(1, 10, 10, hp=0.3)], enemy)).verb is SquadVerb.MOVE
    team.step(view([unit(1, 6, 10, hp=0.3)]))  # nobody in sight: the fight is over
    team.step(view([unit(1, 6, 10, hp=0.3)], enemy))
    assert team.step(view([unit(1, 6, 10, hp=0.2)], enemy)).verb is SquadVerb.MOVE


def test_a_pulled_back_unit_left_alone_rejoins_rather_than_waiting_forever():
    team = Squad()
    enemy = [unit(20, 14, 10)]
    team.step(view(squad((10, 10)), enemy))
    team.step(view([unit(1, 10, 10, hp=0.3)], enemy))  # pulled back
    team.step(view([unit(1, 7, 10, hp=0.3)], enemy))
    assert team.step(view([unit(1, 6, 10, hp=0.3, idle=True)], enemy)).verb is SquadVerb.ATTACK


# ---- chasing what's out of sight


def test_an_enemy_out_of_sight_is_chased_to_where_it_was_last_seen():
    team = Squad()
    team.step(view(squad((5, 5)), [unit(20, 20, 8)]))
    action = team.step(view(squad((5, 5)), remembered=[(0, unit(20, 20, 8), 1)]))
    assert action.verb is SquadVerb.ATTACK_MOVE and action.unit == ALL_UNITS and cell_of(action) == (20, 8)
    assert team.step(view(squad((6, 5)))) == NO_OP  # on its way


def test_a_dead_enemy_is_not_chased():
    team = Squad()
    team.step(view(squad((5, 5)), [unit(20, 20, 8, unit_type="1tnk")], kills=0))
    action = team.step(view(squad((5, 5)), kills=700))
    assert cell_of(action) != (20, 8)  # B3: it searches instead of visiting the body


def test_once_the_squad_reaches_the_last_seen_cell_and_finds_nothing_it_searches():
    team = Squad()
    team.step(view(squad((5, 5)), [unit(20, 20, 8)]))
    team.step(view(squad((5, 5))))
    action = team.step(view(squad((19, 8))))
    assert action.verb is SquadVerb.ATTACK_MOVE and cell_of(action) != (20, 8)


# ---- searching


def test_the_search_starts_at_the_objectives_position():
    objective = Objective(ObjectiveKind.ATTACK, 30, 20)
    action = Squad().step(view(squad((5, 5)), objective=objective))
    assert action.verb is SquadVerb.ATTACK_MOVE and cell_of(action) == (30, 20)


def test_then_it_visits_every_waypoint_nearest_first_and_starts_over():
    team = Squad()
    at = (12, 9)  # no waypoint within ARRIVED; (7, 6) is nearest
    visited = []
    for _ in range(12):
        action = team.step(view(squad(at)))
        if action != NO_OP:
            visited.append(cell_of(action))
            at = cell_of(action)
    grid = {(to_cell(f, W), to_cell(f2, H)) for f in (1 / 6, 1 / 2, 5 / 6) for f2 in (1 / 6, 1 / 2, 5 / 6)}
    assert set(visited[:9]) == grid and visited[0] == (to_cell(1 / 6, W), to_cell(1 / 6, H))
    assert len(visited) > 9  # round two


def test_without_a_position_the_search_uses_the_waypoints():
    action = Squad().step(view(squad((12, 9))))
    assert cell_of(action) == (to_cell(1 / 6, W), to_cell(1 / 6, H))
    nearby = Squad().step(view(squad((5, 5))))  # already within sight of (7, 6): the next nearest
    assert cell_of(nearby) == (to_cell(1 / 6, W), to_cell(1 / 2, H))


def test_a_squad_stuck_short_of_a_point_moves_on():
    team = Squad()
    objective = Objective(ObjectiveKind.ATTACK, 30, 20)
    team.step(view(squad((5, 5)), objective=objective))
    for _ in range(2):
        last = team.step(view(squad((20, 15), idle=True), objective=objective))
    assert cell_of(last) != (30, 20)


def test_an_order_is_sent_again_only_for_units_idle_short_of_it():
    team = Squad()
    objective = Objective(ObjectiveKind.ATTACK, 30, 20)
    first = team.step(view(squad((5, 5), (5, 6)), objective=objective))
    assert team.step(view([unit(1, 29, 20, idle=True), unit(2, 20, 15)], objective=objective)) == NO_OP
    assert team.step(view([unit(1, 10, 10, idle=True), unit(2, 20, 15)], objective=objective)) == first


def test_with_no_units_the_teacher_does_nothing():
    assert Squad().step(view()) == NO_OP


# ---- noise


def test_noise_plays_a_valid_random_action_and_labels_it_with_the_clean_choice():
    clean, noisy = Squad(), Squad(noise=1.0)
    state = view(squad((10, 10), (10, 12)), [unit(20, 12, 10)], [(3, unit(23, 30, 20), 2)])
    played = noisy.step(state)
    assert isinstance(played, LabelledAction) and played.label == clean.step(state)
    SquadCodec().to_commands(played.action, state)  # raises if invalid
    assert noisy.memory.order is None  # the clean order goes out next step


def test_random_actions_are_always_valid():
    rng = random.Random(1)
    state = view([None, unit(2, 10, 10)], [None, None, unit(22, 12, 10)])
    for _ in range(500):
        action = random_action(rng, state)
        assert action.unit in (ALL_UNITS, 1)
        assert action.verb is not SquadVerb.ATTACK or action.target == 2
        assert SquadCodec().to_commands(action, state) is not None


def test_noise_is_the_share_of_steps_and_repeats_for_the_same_battle():
    battle = load_preset("rifle_3v3_triangle")

    def labels(teacher: Teacher) -> list[bool]:
        steps: list[SquadStep] = []
        play_battle(
            BattleEnv(FakeGame(), 200, RewardWeights()),
            battle,
            SquadManager(teacher, on_squad_action=steps.append),
            CommandsCodec(),
        )
        return [step.action is not step.label for step in steps]

    def noisy(noise=0.3):
        return Teacher(
            noise=noise, seed=5, standing_labels=False
        )  # so only noise makes action and label differ

    first, again = labels(noisy()), labels(noisy())
    assert first == again and 0.1 < sum(first) / len(first) < 0.5
    assert not any(labels(noisy(0.0)))


# ---- standing-order labels (C19)


def test_a_no_op_while_an_order_stands_is_labelled_with_that_order():
    team = Squad(standing_labels=True)
    enemy = [unit(20, 12, 10)]
    first = team.step(view(squad((10, 10), (10, 12)), enemy))
    assert first == SquadAction(SquadVerb.ATTACK, ALL_UNITS, target=0)  # sent: action and label are the same
    held = team.step(view(squad((10, 10), (10, 12)), enemy))
    assert held == LabelledAction(NO_OP, first)  # nothing is sent, but the label says what stands


def test_while_lingering_the_label_is_the_order_still_standing():
    team = Squad(settings=TeacherSettings(hurt=0.35, linger=3, regroup=0), standing_labels=True)
    first = team.step(view(squad((10, 10)), [unit(20, 12, 10)]))
    lingering = team.step(view(squad((10, 10)), remembered=[(0, unit(20, 12, 10), 1)]))
    assert lingering == LabelledAction(NO_OP, first)


def test_noise_labels_a_held_order_with_the_order():
    team = Squad(standing_labels=True)
    enemy = [unit(20, 12, 10)]
    first = team.step(view(squad((10, 10)), enemy))
    team.teacher.noise = 1.0
    played = team.step(view(squad((10, 10)), enemy))
    assert isinstance(played, LabelledAction) and played.label == first


def test_with_no_units_or_no_order_standing_the_label_is_a_no_op():
    assert Squad(standing_labels=True).step(view()) == NO_OP
    team = Squad(standing_labels=True)
    team.memory.update(view(squad((10, 10))))
    team.memory.order = None
    team.step(view(squad((10, 10)), [unit(20, 12, 10)]))  # an order is sent
    assert team.step(view()) == NO_OP  # the squad is gone: nothing to hold


@pytest.mark.parametrize("noise", [-0.1, 1.5, True, "0.2"])
def test_a_bad_noise_is_refused(noise):
    with pytest.raises(ValueError, match="noise must be a share of steps"):
        Teacher(noise=noise)


# ---- what it plays on


def test_the_teacher_needs_a_squad_view_and_its_own_memory():
    with pytest.raises(TypeError, match="wrap it in SquadManager"):
        Teacher().act(Observation(1, W, H, (), ()), TeacherMemory())
    with pytest.raises(TypeError, match="needs the TeacherMemory"):
        Teacher().act(view(), object())


def test_make_agent_gives_the_teacher_in_its_squad_manager():
    agent = make_agent("teacher", seed=3)
    assert isinstance(agent, SquadManager) and isinstance(agent.agent, Teacher) and agent.agent.seed == 3


@pytest.mark.parametrize("battle", [load_preset(n) for n in preset_names()] + mix(1, TRAINING_SEEDS), ids=str)
def test_whole_battles_play_through_the_squad_manager_with_nothing_dropped_or_invalid(battle):
    steps: list[SquadStep] = []
    manager = make_agent("teacher")
    manager.on_squad_action = steps.append
    summary = play_battle(BattleEnv(FakeGame(), 500, RewardWeights()), battle, manager, CommandsCodec())
    assert (
        summary.outcome in ("win", "lose", "draw") and summary.invalid_actions == 0 and manager.dropped == []
    )
    assert steps and all(isinstance(step.action, SquadAction) for step in steps)


def test_on_the_fake_game_fog_search_is_no_longer_a_draw():
    """B12: the old teacher waited at the map's center; a plumbing check, not a measure of real play"""
    summary = play_battle(
        BattleEnv(FakeGame(), 500, RewardWeights()),
        load_preset("fog_search"),
        make_agent("teacher"),
        CommandsCodec(),
    )
    assert summary.outcome != "draw"


# ---- settings (6.3)


def test_the_default_settings_are_the_teachers_constants():
    expected = (HURT, PULL_BACK, ARRIVED, CHECKED, STALLED, WAYPOINTS, "value", "attack", LINGER, REGROUP)
    assert TeacherSettings() == TeacherSettings(*expected)
    assert (HURT, LINGER, REGROUP) == (0.0, 3, 4)  # as tuned on tune_v1 (6.3)


def test_by_default_a_hurt_unit_isnt_pulled_back():
    team = Squad(settings=TeacherSettings())
    enemy = [unit(20, 14, 10)]
    team.step(view(squad((10, 10)), enemy))
    assert team.step(view([unit(1, 10, 10, hp=0.1, idle=True)], enemy)).verb is SquadVerb.ATTACK
    assert Teacher().make_memory().settings == TeacherSettings()


def test_settings_reach_the_teachers_decisions():
    team = Squad()
    team.teacher = Teacher(settings=TeacherSettings(hurt=0.5), standing_labels=False)
    team.memory = team.teacher.make_memory()
    enemy = [unit(20, 14, 10)]
    team.step(view(squad((10, 10)), enemy))
    assert team.step(view([unit(1, 10, 10, hp=0.45)], enemy)).verb is SquadVerb.MOVE  # 0.45 is hurt at 0.5


@pytest.mark.parametrize(("focus", "target"), [("value", 1), ("hp", 0), ("nearest", 2)])
def test_the_focus_rule_picks_the_target(focus, target):
    tank, rifle, near = unit(20, 13, 10, 0.3, unit_type="1tnk"), unit(21, 14, 10, 0.5), unit(22, 11, 10, 0.9)
    team = Squad()
    team.teacher = Teacher(settings=TeacherSettings(focus=focus), standing_labels=False)
    team.memory = team.teacher.make_memory()
    assert team.step(view(squad((10, 10)), [tank, rifle, near])).target == target


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"hurt": 1.5}, "hurt 1.5 must be a share of health"),
        ({"pull_back": -1}, "pull_back -1 must be a whole number"),
        ({"stalled": 2.5}, "stalled 2.5 must be a whole number"),
        ({"waypoints": ()}, r"waypoints \(\) must be fractions"),
        ({"focus": "random"}, "focus 'random' must be one of: value, hp, nearest"),
    ],
)
def test_bad_settings_are_refused(changes, problem):
    with pytest.raises(ValueError, match=problem):
        TeacherSettings(**changes)


def test_engaging_by_attack_move_heads_for_the_focus_and_resends_only_for_a_new_one():
    team = Squad()
    team.teacher = Teacher(settings=TeacherSettings(engage="attack_move"), standing_labels=False)
    team.memory = team.teacher.make_memory()
    first = team.step(view(squad((10, 10)), [unit(20, 13, 10)]))
    assert first.verb is SquadVerb.ATTACK_MOVE and first.unit == ALL_UNITS and cell_of(first) == (13, 10)
    assert (
        team.step(view(squad((10, 10)), [unit(20, 12, 11)])) == NO_OP
    )  # the same focus, moved: no new order
    second = team.step(view(squad((10, 10)), [None, unit(21, 14, 9)]))
    assert cell_of(second) == (14, 9)


def lingering(steps: int) -> Squad:
    team = Squad()
    team.teacher = Teacher(settings=TeacherSettings(linger=steps), standing_labels=False)
    team.memory = team.teacher.make_memory()
    return team


def test_with_linger_the_orders_stand_while_the_focus_is_briefly_out_of_sight():
    team = lingering(2)
    team.step(view(squad((10, 10)), [unit(20, 14, 10)]))
    assert team.step(view(squad((11, 10)))) == NO_OP
    assert team.step(view(squad((12, 10)))) == NO_OP
    assert team.step(view(squad((12, 10)))).verb is SquadVerb.ATTACK_MOVE  # 3 steps unseen: chase it


def test_lingering_stops_once_every_unit_is_idle():
    team = lingering(5)
    team.step(view(squad((10, 10)), [unit(20, 14, 10)]))
    assert team.step(view(squad((12, 10), idle=True))).verb is SquadVerb.ATTACK_MOVE


def test_with_regroup_a_spread_squad_gathers_at_a_fixed_point_before_searching_on():
    team = Squad()
    team.teacher = Teacher(settings=TeacherSettings(regroup=4), standing_labels=False)
    team.memory = team.teacher.make_memory()
    objective = Objective(ObjectiveKind.ATTACK, 30, 20)
    assert cell_of(team.step(view(squad((10, 10), (11, 10)), objective=objective))) == (30, 20)  # together
    spread = team.step(view(squad((20, 15), (10, 10)), objective=objective))
    assert spread.verb is SquadVerb.ATTACK_MOVE and cell_of(spread) == (15, 12)  # 5 cells from the center
    assert team.step(view(squad((18, 14), (12, 11)), objective=objective)) == NO_OP  # the same point
    assert cell_of(team.step(view(squad((16, 13), (14, 12)), objective=objective))) == (30, 20)  # gathered
