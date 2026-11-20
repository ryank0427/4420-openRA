from openra_agent.battle.scenario import MAX_SQUAD_SIZE, Scenario, UnitSpec
from openra_agent.core.types import Observation, Unit
from openra_agent.squads.tracker import SquadTracker

# Creates a Unit for use in tracker tests
def unit(actor_id: int, type: str, x: int, y: int) -> Unit:
    return Unit(
        actor_id=actor_id,
        type=type,
        cell_x = x,
        cell_y = y,
        hp=1.0,
        attack_range=4.0,
        is_idle=True,
    )

# Creates an Observation containing the given friendly units
def observation(
        *own_units: Unit,
        enemy_units: tuple[Unit, ...] = (),
) -> Observation:
    return Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=own_units,
        enemy_units=enemy_units,
    )

# Tests that the tracker finds all squads defined in the scenario
def test_squads_returns_squads_in_scenario():
    scenario = Scenario(
        "test",
        20,
        12,
        own = (
            UnitSpec("e1", 3, 5, squad=0),
            UnitSpec("e1", 4, 5, squad=0),
            UnitSpec("1tnk", 5, 5, squad=1),
        ),
    )

    tracker = SquadTracker(scenario)

    assert tracker.squads() == [0, 1]

# Tests that a squad starts with all of its unit slots empty
def test_own_slots_start_empty():
    scenario = Scenario(
        "test",
        20,
        12,
        own=(UnitSpec("e1", 3, 5, squad=0),),
    )

    tracker = SquadTracker(scenario)

    assert tracker.own_slots(0) == (None,) * MAX_SQUAD_SIZE

# Tests that observed units are assigned to the correct squad and slot
# Observation order should not affect the assignment
def test_update_assigns_to_their_squad_slots():
    scenario = Scenario(
        "test",
        20,
        12,
        own=(
            UnitSpec("e1", 3, 5, squad=0),
            UnitSpec("e1", 4, 5, squad=0),
            UnitSpec("1tnk", 5, 5, squad=1),
        ),
    )

    tracker = SquadTracker(scenario)

    state = observation(
        unit(103, "1tnk", 5, 5),
        unit(101, "e1", 3, 5),
        unit(102, "e1", 4, 5),
    )

    tracker.update(state)

    assert tracker.own_slots(0) == (101, 102, None, None, None)
    assert tracker.own_slots(1) == (103, None, None, None, None)

# Tests that surviving units keep the same slot when another unit dies
def test_unit_keeps_same_slot_after_another_unit_dies():
    scenario = Scenario(
        "test",
        20,
        12,
        own=(
            UnitSpec("e1", 3, 5, squad=0),
            UnitSpec("e1", 4, 5, squad=0),
        ),
    )

    tracker = SquadTracker(scenario)

    first = observation(
        unit(101, "e1", 3, 5),
        unit(102, "e1", 4, 5),
    )

    tracker.update(first)

    second = observation(
        unit(102, "e1", 7, 5),
    )

    tracker.update(second)

    assert tracker.own_slots(0) == (None, 102, None, None, None)

# Tests that removing a unit from one squad does not affect another squad
def test_removing_unit_from_one_squad_does_not_change_other_squad():
    scenario = Scenario(
        "test",
        20,
        12,
        own=(
            UnitSpec("e1", 3, 5, squad=0),
            UnitSpec("1tnk", 5, 5, squad=1),
        ),
    )

    tracker = SquadTracker(scenario)

    tracker.update(
        observation(
            unit(101, "e1", 3, 5),
            unit(201, "1tnk", 5, 5),
        )
    )

    tracker.update(
        observation(
            unit(201, "1tnk", 8, 5),
        )
    )

    assert tracker.own_slots(0) == (None, None, None, None, None)
    assert tracker.own_slots(1) == (201, None, None, None, None)

# Tests that enemy slots start empty before any observation is processed
def test_enemy_slots_start_empty():
    scenario = Scenario(
        "test",
        20,
        12,
        own=(UnitSpec("e1", 3, 5, squad=0),),
    )

    tracker = SquadTracker(scenario)

    assert tracker.enemy_slots(0) == (None,) * MAX_SQUAD_SIZE

# Tests that a squad tracks visible enemy units
def test_enemy_slots_track_visible_enemies():
    scenario = Scenario(
        "test",
        20,
        12,
        own=(UnitSpec("e1", 3, 5, squad=0),),
    )

    tracker = SquadTracker(scenario)

    state = observation(
        unit(101, "e1", 3, 5),
        enemy_units=(
            unit(201, "e3", 10, 5),
            unit(202, "e1", 12, 5),
        ),
    )

    tracker.update(state)

    assert tracker.enemy_slots(0) == (201, 202, None, None, None)

# Tests that an enemy is removed from the slots when it is no longer visible
def test_enemy_is_removed_when_no_longer_visible():
    scenario = Scenario(
        "test",
        20,
        12,
        own=(UnitSpec("e1", 3, 5, squad=0),),
    )

    tracker = SquadTracker(scenario)

    tracker.update(
        observation(
            unit(101, "e1", 3, 5),
            enemy_units=(unit(201, "e3", 10, 5),),
        )
    )

    assert tracker.enemy_slots(0) == (201, None, None, None, None,)

    tracker.update(
        observation(
            unit(101, "e1", 4, 5),
            enemy_units=(),
        )
    )

    assert tracker.enemy_slots(0) == (None, None, None, None, None)

# Tests that each squad tracks the enemies closest to that squad first
def test_each_squad_orders_enemies_by_distance():
    scenario = Scenario(
        "test",
        20,
        12,
        own=(
            UnitSpec("e1", 2, 5, squad=0),
            UnitSpec("e1", 18, 5, squad=1),
        ),
    )

    tracker = SquadTracker(scenario)

    tracker.update(
        observation(
            unit(101, "e1", 2, 5),
            unit(102, "e1", 18, 5),
            enemy_units=(
                unit(201, "e3", 4, 5),
                unit(202, "e3", 16, 5),
            ),
        )
    )

    assert tracker.enemy_slots(0)[:2] == (201, 202)
    assert tracker.enemy_slots(1)[:2] == (202, 201)