"""The squad tracker: own squads and slots, the reserve and the new-unit rule, and each squad's enemy slots."""

import pytest

from openra_agent.battle.scenario import MAX_SQUAD_SIZE, Scenario, UnitSpec
from openra_agent.core.types import Observation, Unit
from openra_agent.squads.tracker import (
    ENEMY_SLOTS,
    FORGET_AFTER,
    SquadFull,
    SquadTracker,
    join_nearest_squad,
)


def unit(actor_id: int, x: int = 5, y: int = 5, unit_type: str = "e1") -> Unit:
    return Unit(actor_id, unit_type, x, y, 1.0, 5.0, True)


def observe(own=(), enemy=(), kills=0) -> Observation:
    return Observation(10, 40, 30, tuple(own), tuple(enemy), kills_cost=kills, deaths_cost=0)


def scenario(squads: list[int], types: list[str] | None = None) -> Scenario:
    types = types or ["e1"] * len(squads)
    own = [UnitSpec(t, 3, 1 + i, squad=s) for i, (t, s) in enumerate(zip(types, squads, strict=True))]
    return Scenario("t", 40, 30, own, [UnitSpec("e1", 30, 5)])


def started(squads: list[int]) -> SquadTracker:
    """a tracker after the first observation of a scenario with these squads; our units are ids 1, 2, ..."""
    tracker = SquadTracker(scenario(squads))
    tracker.update(observe([unit(i + 1, 3, 1 + i) for i in range(len(squads))]))
    return tracker


# ---- own squads and slots


def test_squads_and_slots_start_from_the_scenario():
    tracker = started([0, 0, 1, 0, 1])
    assert tracker.squads() == [0, 1]
    assert tracker.own_slots(0) == (1, 2, 4, None, None) and tracker.own_slots(1) == (3, 5, None, None, None)
    assert tracker.members(1) == [3, 5] and tracker.squad_of(4) == 0 and tracker.reserve() == ()
    assert len(tracker.own_slots(0)) == MAX_SQUAD_SIZE and len(tracker.enemy_slots(0)) == ENEMY_SLOTS


def test_the_scenarios_squad_numbers_are_the_trackers_squad_ids():
    tracker = started([2, 0, 1, 2])
    assert tracker.squads() == [0, 1, 2]
    assert [tracker.squad_of(actor_id) for actor_id in (1, 2, 3, 4)] == [2, 0, 1, 2]


def test_every_unit_is_in_exactly_one_squad():
    tracker = started([0, 1, 0, 2, 1, 0])
    placed = [actor_id for squad in tracker.squads() for actor_id in tracker.members(squad)]
    assert sorted(placed) == [1, 2, 3, 4, 5, 6]


def test_a_first_observation_unlike_the_scenario_is_a_clear_error():
    tracker = SquadTracker(scenario([0, 0], ["e1", "1tnk"]))
    with pytest.raises(ValueError, match=r"in actor-id order, aren't the scenario's \['e1', '1tnk'\]"):
        tracker.update(observe([unit(1), unit(2)]))


def test_a_dead_unit_frees_its_slot_and_no_other_slot_moves():
    tracker = started([0, 0, 0])
    tracker.update(observe([unit(1), unit(3)]))
    assert tracker.own_slots(0) == (1, None, 3, None, None)


def test_a_unit_keeps_its_slot_across_steps():
    tracker = started([0, 0, 0])
    for step in range(5):
        tracker.update(observe([unit(3, 9, step), unit(1, 2, step), unit(2, 5, 5)]))  # moving, in any order
        assert tracker.own_slots(0) == (1, 2, 3, None, None)


def test_an_empty_squad_is_removed_and_its_id_never_reused():
    tracker = started([0, 1])
    tracker.update(observe([unit(1)]))
    assert tracker.squads() == [0]
    assert tracker.new_squad() == 2


def test_a_new_squad_left_empty_is_removed_at_the_next_update():
    tracker = started([0])
    new = tracker.new_squad()
    assert tracker.squads() == [0, new] and tracker.members(new) == []
    tracker.update(observe([unit(1)]))
    assert tracker.squads() == [0]


def test_a_full_squad_refuses_another_unit():
    tracker = started([0] * 5 + [1])
    with pytest.raises(SquadFull, match="squad 0 has 5 of 5 units: no room for 1 more"):
        tracker.move(6, 0)
    assert tracker.squad_of(6) == 1  # nothing changed


def test_moving_keeps_the_slot_number_when_its_free():
    tracker = started([0, 0, 1])
    assert tracker.move(2, 1) == 1 and tracker.own_slots(1) == (3, 2, None, None, None)
    assert tracker.move(1, 1) == 2  # slot 0 is taken there: the lowest free one
    assert tracker.squads() == [1]  # squad 0 emptied and was removed


def test_split_keeps_slot_numbers_and_a_full_squad_can_split_three_and_three():
    tracker = started([0] * 5)
    new = tracker.split(0, [4, 5])
    assert tracker.own_slots(0) == (1, 2, 3, None, None)
    assert tracker.own_slots(new) == (None, None, None, 4, 5)
    tracker.update(observe([unit(i) for i in range(1, 7)]), place_new=lambda t, u: t.add(u.actor_id, new))
    assert tracker.members(new) == [6, 4, 5]  # a 6th unit, then 3 and 3


def test_merge_keeps_slots_where_free_and_refuses_when_they_dont_fit():
    tracker = started([0, 0, 0, 1, 1, 1])
    with pytest.raises(SquadFull, match="no room for 3 more"):
        tracker.merge(0, 1)
    tracker.to_reserve(6)
    tracker.merge(0, 1)
    assert tracker.own_slots(0) == (1, 2, 3, 4, 5) and tracker.squads() == [0] and tracker.reserve() == (6,)


def test_disband_deletes_the_squad_and_reserves_its_units():
    tracker = started([0, 1, 1])
    tracker.disband(1)
    assert tracker.squads() == [0] and tracker.reserve() == (2, 3) and tracker.squad_of(2) is None
    tracker.add(3, 0)
    assert tracker.members(0) == [1, 3] and tracker.reserve() == (2,)


def test_at_most_six_squads():
    tracker = started([0, 1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="already 6 squads"):
        tracker.new_squad()


def test_add_needs_a_unit_in_the_reserve():
    tracker = started([0, 1])
    with pytest.raises(ValueError, match="isn't in the reserve: use move"):
        tracker.add(1, 1)


def test_an_unknown_squad_or_unit_is_a_clear_error():
    tracker = started([0, 1])
    with pytest.raises(ValueError, match=r"there is no squad 7; the squads are \[0, 1\]"):
        tracker.own_slots(7)
    with pytest.raises(ValueError, match="no squad 7"):
        tracker.disband(7)
    with pytest.raises(ValueError, match="unit 99 isn't one of our tracked units"):
        tracker.to_reserve(99)


# ---- new units during a battle


def test_a_new_unit_goes_to_the_reserve_unless_a_rule_places_it():
    tracker = started([0])
    assert tracker.update(observe([unit(1), unit(9)])) == [9]
    assert tracker.reserve() == (9,) and tracker.squad_of(9) is None


def test_a_reserved_unit_that_dies_leaves_the_reserve():
    tracker = started([0])
    tracker.update(observe([unit(1), unit(9)]))
    tracker.update(observe([unit(1)]))
    assert tracker.reserve() == ()


def test_the_default_rule_joins_the_nearest_squad_with_room_then_starts_one():
    tracker = SquadTracker(scenario([0, 0, 0, 0, 0, 1]))
    five, far = [unit(i, 3, i) for i in range(1, 6)], unit(6, 30, 20)
    tracker.update(observe([*five, far]))
    tracker.update(observe([*five, far, unit(7, 4, 3)]), join_nearest_squad)
    assert tracker.squad_of(7) == 1  # squad 0 is nearer, but full
    fill = [unit(i, 30, 20) for i in range(8, 11)]
    tracker.update(observe([*five, far, unit(7, 4, 3), *fill]), join_nearest_squad)
    tracker.update(observe([*five, far, unit(7, 4, 3), *fill, unit(11, 4, 3)]), join_nearest_squad)
    assert len(tracker.members(1)) == 5 and tracker.squad_of(11) == 2  # both full: a new squad


def test_with_six_full_squads_a_new_unit_stays_in_the_reserve():
    tracker = SquadTracker()
    thirty = [unit(i, 3, 1) for i in range(1, 31)]
    tracker.update(observe(thirty), join_nearest_squad)
    assert len(tracker.squads()) == 6 and all(len(tracker.members(s)) == 5 for s in tracker.squads())
    tracker.update(observe([*thirty, unit(99, 3, 1)]), join_nearest_squad)
    assert tracker.reserve() == (99,)


def test_without_a_scenario_the_default_rule_fills_squads_in_turn():
    tracker = SquadTracker()
    tracker.update(observe([unit(i, 3, i) for i in range(1, 8)]), join_nearest_squad)
    assert [tracker.members(s) for s in tracker.squads()] == [[1, 2, 3, 4, 5], [6, 7]]


# ---- enemy slots


def test_enemies_take_slots_nearest_the_squad_first_and_keep_them_out_of_sight():
    tracker = started([0])
    tracker.update(observe([unit(1, 3, 1)], [unit(20, 30, 1), unit(21, 10, 1), unit(22, 20, 1)]))
    assert tracker.enemy_slots(0) == (21, 22, 20, None, None)
    tracker.update(observe([unit(1, 3, 1)], [unit(20, 30, 1)]))  # two out of sight, no kills
    assert tracker.enemy_slots(0) == (21, 22, 20, None, None)
    assert tracker.last_seen(21) == unit(21, 10, 1)


def test_each_squad_has_its_own_enemy_slots():
    tracker = SquadTracker(scenario([0, 1]))
    tracker.update(observe([unit(1, 3, 1), unit(2, 35, 1)], [unit(20, 30, 1), unit(21, 10, 1)]))
    assert tracker.enemy_slots(0) == (21, 20, None, None, None)
    assert tracker.enemy_slots(1) == (20, 21, None, None, None)


def test_a_known_death_frees_an_enemy_slot_for_a_newly_seen_enemy():
    tracker = started([0])
    tracker.update(observe([unit(1)], [unit(20, 9, 5), unit(21, 10, 5, "1tnk")], kills=0))
    tracker.update(
        observe([unit(1)], [unit(20, 9, 5)], kills=700)
    )  # the tank vanished as kills_cost rose by 700
    assert tracker.enemy_slots(0) == (20, None, None, None, None) and tracker.last_seen(21) is None
    tracker.update(observe([unit(1)], [unit(20, 9, 5), unit(30, 12, 5)], kills=700))
    assert tracker.enemy_slots(0) == (20, 30, None, None, None)


def test_a_death_that_cant_be_told_apart_frees_nothing():
    tracker = started([0])
    tracker.update(observe([unit(1)], [unit(20), unit(21)], kills=0))
    tracker.update(observe([unit(1)], [], kills=100))  # two riflemen vanished, one died: which?
    assert tracker.enemy_slots(0) == (20, 21, None, None, None)


def test_an_enemy_unseen_too_long_is_forgotten():
    tracker = started([0])
    tracker.update(observe([unit(1)], [unit(20)]))
    for _ in range(FORGET_AFTER - 1):
        tracker.update(observe([unit(1)]))
    assert tracker.enemy_slots(0)[0] == 20
    tracker.update(observe([unit(1)]))
    assert tracker.enemy_slots(0)[0] is None and tracker.last_seen(20) is None


def test_how_long_to_remember_can_be_set():
    tracker = SquadTracker(scenario([0]), forget_after=2)
    tracker.update(observe([unit(1)], [unit(20)]))
    tracker.update(observe([unit(1)]))
    assert tracker.enemy_slots(0)[0] == 20
    tracker.update(observe([unit(1)]))
    assert tracker.enemy_slots(0)[0] is None
    with pytest.raises(ValueError, match="forget_after must be a whole number of steps, at least 1, not 0"):
        SquadTracker(forget_after=0)


def test_a_sixth_enemy_waits_while_every_slotted_enemy_is_in_sight():
    tracker = started([0])
    six = [unit(20 + i, 10 + i, 5) for i in range(6)]
    tracker.update(observe([unit(1)], six, kills=0))
    assert tracker.enemy_slots(0) == (20, 21, 22, 23, 24)
    tracker.update(observe([unit(1)], six[1:], kills=100))  # 20 died
    assert tracker.enemy_slots(0) == (25, 21, 22, 23, 24)


def test_a_waiting_enemy_takes_the_slot_of_the_one_unseen_longest():
    tracker = started([0])
    e = {i: unit(i, i - 10, 5) for i in range(20, 27)}
    tracker.update(observe([unit(1)], [e[i] for i in range(20, 26)]))
    assert tracker.enemy_slots(0) == (20, 21, 22, 23, 24)  # 25 waits
    tracker.update(observe([unit(1)], [e[20], e[22], e[23], e[24]]))  # 21 and 25 out of sight: nobody waits
    assert tracker.enemy_slots(0) == (20, 21, 22, 23, 24)
    tracker.update(observe([unit(1)], [e[20], e[22], e[24], e[25]]))  # 21 unseen 2 steps, 23 unseen 1
    assert tracker.enemy_slots(0) == (20, 25, 22, 23, 24)
    tracker.update(observe([unit(1)], [e[20], e[22], e[24], e[25], e[26]]))
    assert tracker.enemy_slots(0) == (20, 25, 22, 26, 24)  # 23 was the only one out of sight
