from openra_agent.battle.scenario import Scenario
from openra_agent.squads.action import ALL_UNITS, SquadAction, SquadCodec, SquadVerb
from openra_agent.squads.tracker import SquadTracker
from openra_agent.battle.scenario import Scenario, UnitSpec
from openra_agent.core.types import Observation, Unit, Verb

def test_no_op_returns_no_commands():
    # Tests that NO_OP does not create any commands
    scenario = Scenario(
        name="test",
        width=20,
        height=12,
    )

    tracker = SquadTracker(scenario)
    codec = SquadCodec(tracker, 0)

    commands = codec.to_commands(SquadAction(SquadVerb.NO_OP), None)

# Test that STOP creates a command for one selected squad unit
def test_stop_one_unit():
    scenario = Scenario(
        name="test",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
            UnitSpec("e1", 3, 2, squad=0),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
            Unit(102, "e1", 3, 2, 1.0, 4.0, True),
        ),
        enemy_units=(),
    )

    tracker = SquadTracker(scenario)
    tracker.update(state)
    codec = SquadCodec(tracker, 0)

    commands = codec.to_commands(
        SquadAction(SquadVerb.STOP, unit=1),
        state,
    )
    
    assert len(commands) == 1
    assert commands[0].verb == Verb.STOP
    assert commands[0].actor_id == 102

# Test that ALL_UNITS creates a STOP command for every unit in the squad
def test_stop_all_units():
    scenario = Scenario(
        name="test",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
            UnitSpec("e1", 3, 2, squad=0),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
            Unit(102, "e1", 3, 2, 1.0, 4.0, True),
        ),
        enemy_units=(),
    )

    tracker = SquadTracker(scenario)
    tracker.update(state)
    codec = SquadCodec(tracker, 0)

    commands = codec.to_commands(
        SquadAction(SquadVerb.STOP, unit=ALL_UNITS),
        state,
    )

    assert [command.actor_id for command in commands] == [101, 102]
    assert all(command.verb == Verb.STOP for command in commands)

# Tests that MOVE converts normalized coordinates to map coordinates
def test_move_unit():
    scenario = Scenario(
        name="test",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
        ),
        enemy_units=(),
    )

    tracker = SquadTracker(scenario)
    tracker.update(state)
    codec = SquadCodec(tracker, 0)

    commands = codec.to_commands(
        SquadAction(
            SquadVerb.MOVE,
            unit=0,
            x=0.5,
            y=0.5
        ),
        state,
    )

    assert len(commands) == 1
    assert commands[0].verb == Verb.MOVE
    assert commands[0].actor_id == 101
    assert commands[0].target_x == 10
    assert commands[0].target_y == 6

def test_attack_move_all_units():
    scenario = Scenario(
        name="test",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
            UnitSpec("e1", 3, 2, squad=0),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
            Unit(102, "e1", 3, 2, 1.0, 4.0, True),
        ),
        enemy_units=(),
    )

    tracker = SquadTracker(scenario)
    tracker.update(state)
    codec = SquadCodec(tracker, 0)

    commands = codec.to_commands(
        SquadAction(
            SquadVerb.ATTACK_MOVE,
            unit=ALL_UNITS,
            x=0.75,
            y=0.5
        ),
        state,
    )

    assert [command.actor_id for command in commands] == [101, 102]
    assert all(command.verb == Verb.ATTACK_MOVE for command in commands)
    assert all(command.target_x == 15 for command in commands)
    assert all(command.target_y == 6 for command in commands)

# Tests that ATTACK converts an enemy slot to the correct actor ID
def test_attack_enemy():
    scenario = Scenario(
        name="test",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
        ),
        enemy_units=(
            Unit(201, "e1", 10, 2, 1.0, 4.0, True),
        ),
    )

    tracker = SquadTracker(scenario)
    tracker.update(state)
    codec = SquadCodec(tracker, 0)

    commands = codec.to_commands(
        SquadAction(
            SquadVerb.ATTACK,
            unit=0,
            target=0,
        ),
        state,
    )

    assert len(commands) == 1
    assert commands[0].verb == Verb.ATTACK
    assert commands[0].actor_id == 101
    assert commands[0].target_actor_id == 201

# Edge cases

#Tests that selecting an empty friendly slot creates no command
def test_empty_unit_slot_returns_no_commands():
    scenario = Scenario(
        name="test",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
        ),
        enemy_units=(),
    )

    tracker = SquadTracker(scenario)
    tracker.update(state)
    codec = SquadCodec(tracker, 0)

    commands = codec.to_commands(
        SquadAction(SquadVerb.STOP, unit=1),
        state,
    )

    assert commands == []

# Tests that attacking an empty enemy slot creates no command
def test_empty_enemy_slot_returns_no_commands():
    scenario = Scenario(
        name="test",
        width=20,
        height=12,
        own=(
            UnitSpec("e1", 2, 2, squad=0),
        ),
    )

    state = Observation(
        tick=1,
        map_width=20,
        map_height=12,
        own_units=(
            Unit(101, "e1", 2, 2, 1.0, 4.0, True),
        ),
        enemy_units=(),
    )

    tracker = SquadTracker(scenario)
    tracker.update(state)
    codec = SquadCodec(tracker, 0)

    commands = codec.to_commands(
        SquadAction(SquadVerb.ATTACK, unit=0, target=0),
        state,
    )

    assert commands == []