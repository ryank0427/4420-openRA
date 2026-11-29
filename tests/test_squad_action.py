"""Step 4.3: SquadAction and SquadCodec, which turns one squad's action into commands, reading slots from its view."""

import math
import random

import pytest

from openra_agent.battle.scenario import MAX_SQUAD_SIZE
from openra_agent.core.interfaces import CommandsAction
from openra_agent.core.types import Command, Observation, Unit, Verb
from openra_agent.squads.action import (
    ALL_UNITS,
    SquadAction,
    SquadCodec,
    SquadVerb,
    action_problems,
    to_cell,
    to_fraction,
)
from openra_agent.squads.observation import RememberedEnemy, SquadObservation
from openra_agent.squads.tracker import ENEMY_SLOTS

CODEC = SquadCodec()


def unit(actor_id: int, x: int = 5, y: int = 5) -> Unit:
    return Unit(actor_id, "e1", x, y, 1.0, 5.0, True)


def view(
    own=(101, 102, None, None, None), seen=(201, None, None, None, None), remembered=(), width=20, height=12
):
    """own and seen give actor ids by slot; remembered gives (slot, actor id, x, y)"""
    own_slots = tuple(unit(a, 2 + i, 2) if a is not None else None for i, a in enumerate(own))
    enemy_slots = tuple(unit(a, 10 + i, 2) if a is not None else None for i, a in enumerate(seen))
    memory: list[RememberedEnemy | None] = [None] * ENEMY_SLOTS
    for slot, actor_id, x, y in remembered:
        memory[slot] = RememberedEnemy(unit(actor_id, x, y), 3)
    return SquadObservation(
        1,
        width,
        height,
        tuple(u for u in own_slots if u is not None),
        tuple(u for u in enemy_slots if u is not None),
        own_slots=own_slots,
        enemy_slots=enemy_slots,
        remembered=tuple(memory),
    )


def commands(action: SquadAction, state: SquadObservation | None = None) -> list[Command]:
    return CODEC.to_commands(action, state if state is not None else view())


# ---- each verb


def test_no_op_gives_no_commands():
    assert commands(SquadAction(SquadVerb.NO_OP)) == []


def test_stop_one_slot_or_all_units():
    assert commands(SquadAction(SquadVerb.STOP, unit=1)) == [Command(Verb.STOP, 102)]
    assert commands(SquadAction(SquadVerb.STOP, unit=ALL_UNITS)) == [
        Command(Verb.STOP, 101),
        Command(Verb.STOP, 102),
    ]


def test_move_and_attack_move_go_to_a_cell_in_the_playable_area():
    state = view(width=20, height=12)  # playable x 1-18, y 1-10
    assert commands(SquadAction(SquadVerb.MOVE, unit=0, x=0.5, y=0.5), state) == [
        Command(Verb.MOVE, 101, target_x=10, target_y=6)  # 1 + round(0.5 * 17), 1 + round(0.5 * 9)
    ]
    corner = commands(SquadAction(SquadVerb.ATTACK_MOVE, unit=ALL_UNITS, x=1.0, y=1.0), state)
    assert corner == [Command(Verb.ATTACK_MOVE, a, target_x=18, target_y=10) for a in (101, 102)]
    origin = commands(SquadAction(SquadVerb.MOVE, x=0.0, y=0.0), state)
    assert {(c.target_x, c.target_y) for c in origin} == {(1, 1)}


def test_attack_a_visible_enemy_by_its_slot():
    assert commands(SquadAction(SquadVerb.ATTACK, unit=0, target=0)) == [
        Command(Verb.ATTACK, 101, target_actor_id=201)
    ]


def test_attack_on_an_enemy_out_of_sight_moves_to_where_it_was_last_seen():
    state = view(seen=(None,) * 5, remembered=[(2, 203, 14, 7)])
    assert commands(SquadAction(SquadVerb.ATTACK, unit=ALL_UNITS, target=2), state) == [
        Command(Verb.ATTACK_MOVE, a, target_x=14, target_y=7) for a in (101, 102)
    ]  # never an attack on the hidden actor


def test_an_empty_unit_or_enemy_slot_gives_no_commands():
    assert commands(SquadAction(SquadVerb.STOP, unit=2)) == []
    assert commands(SquadAction(SquadVerb.ATTACK, unit=0, target=4)) == []
    assert commands(SquadAction(SquadVerb.MOVE), view(own=(None,) * 5)) == []


def test_after_slot_0_dies_slot_1_is_still_slot_1():
    state = view(own=(None, 102, None, None, None))
    assert commands(SquadAction(SquadVerb.STOP, unit=1), state) == [Command(Verb.STOP, 102)]
    assert commands(SquadAction(SquadVerb.STOP, unit=0), state) == []


# ---- bad actions


@pytest.mark.parametrize(
    ("action", "problem"),
    [
        (SquadAction(SquadVerb.STOP, unit=-2), "unit -2 must be ALL_UNITS (-1) or an own slot, 0-4"),
        (SquadAction(SquadVerb.STOP, unit=MAX_SQUAD_SIZE), "unit 5 must be ALL_UNITS"),
        (SquadAction(SquadVerb.STOP, unit=True), "unit True must be ALL_UNITS"),
        (SquadAction(SquadVerb.ATTACK, target=-1), "target -1 must be an enemy slot, 0-4"),
        (SquadAction(SquadVerb.ATTACK, target=ENEMY_SLOTS), "target 5 must be an enemy slot"),
        (SquadAction(SquadVerb.MOVE, x=1.01), "x 1.01 must be a number from 0 to 1"),
        (SquadAction(SquadVerb.MOVE, y=-0.1), "y -0.1 must be a number from 0 to 1"),
        (SquadAction(SquadVerb.MOVE, x=math.nan), "x nan must be a number from 0 to 1"),
        (SquadAction("move"), "verb 'move' must be a SquadVerb"),
    ],
)
def test_a_bad_value_is_a_clear_error(action, problem):
    found = action_problems(action)
    assert len(found) == 1 and found[0].startswith(problem)
    with pytest.raises(ValueError, match="bad SquadAction"):
        commands(action)


def test_the_codec_takes_squad_actions_and_squad_views_only():
    with pytest.raises(TypeError, match="SquadCodec converts a SquadAction, not CommandsAction"):
        CODEC.to_commands(CommandsAction(), view())
    with pytest.raises(TypeError, match="needs a squad's SquadObservation, not Observation"):
        CODEC.to_commands(SquadAction(), Observation(1, 20, 12, (), ()))


# ---- coordinates


@pytest.mark.parametrize("size", [3, 4, 12, 30, 41])
def test_cells_and_fractions_round_trip_across_the_playable_area(size):
    for cell in range(1, size - 1):
        assert to_cell(to_fraction(cell, size), size) == cell
    assert to_cell(0.0, size) == 1 and to_cell(1.0, size) == max(1, size - 2)
    assert to_fraction(0, size) in (0.0, 0.5) and to_fraction(size - 1, size) in (1.0, 0.5)


def test_every_random_valid_action_gives_valid_commands_for_the_squads_own_units():
    rng = random.Random(4)
    for _ in range(2000):
        own = tuple(100 + i if rng.random() < 0.6 else None for i in range(MAX_SQUAD_SIZE))
        seen = [200 + i if rng.random() < 0.4 else None for i in range(ENEMY_SLOTS)]
        remembered = [
            (i, 200 + i, rng.randint(1, 28), rng.randint(1, 20)) for i in range(ENEMY_SLOTS) if not seen[i]
        ]
        state = view(own, tuple(seen), remembered[: rng.randint(0, len(remembered))], 30, 22)
        action = SquadAction(
            rng.choice(list(SquadVerb)),
            rng.choice([ALL_UNITS, *range(MAX_SQUAD_SIZE)]),
            rng.randrange(ENEMY_SLOTS),
            rng.random(),
            rng.random(),
        )
        members = {u.actor_id for u in state.own_units}
        for command in CODEC.to_commands(action, state):
            assert command.actor_id in members
            if command.verb is Verb.ATTACK:
                assert command.target_actor_id in {u.actor_id for u in state.enemy_units}
            else:
                assert command.target_x is None or (
                    1 <= command.target_x <= 28 and 1 <= command.target_y <= 20
                )
