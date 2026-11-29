"""Step 7.2 (C16): a squad's view encodes to exactly STATE_SIZE numbers in a fixed layout."""

import random

import pytest

from openra_agent.battle.scenario import MAX_SQUAD_SIZE
from openra_agent.core.types import Observation, Unit
from openra_agent.render.state_vector import STATE_SIZE, state_vector
from openra_agent.squads.action import SquadAction, SquadVerb, decode, encode, to_cell
from openra_agent.squads.objectives import Objective, ObjectiveKind
from openra_agent.squads.observation import RememberedEnemy, SquadObservation
from openra_agent.squads.tracker import ENEMY_SLOTS

W, H = 33, 23  # playable cells 1-31 and 1-21: to_fraction is (cell - 1) / 30 and / 20


def unit(actor_id, x, y, hp=1.0):
    return Unit(actor_id, "e1", x, y, hp, 5.0, False)


def view(own=(), seen=(), remembered=(), objective=None, width=W, height=H):
    """own and seen by slot, None for an empty one; remembered gives (slot, unit)"""
    own_slots = tuple(own) + (None,) * (MAX_SQUAD_SIZE - len(own))
    enemy_slots = tuple(seen) + (None,) * (ENEMY_SLOTS - len(seen))
    memory = [None] * ENEMY_SLOTS
    for slot, last in remembered:
        memory[slot] = RememberedEnemy(last, 4)
    return SquadObservation(
        1,
        width,
        height,
        tuple(u for u in own_slots if u),
        tuple(u for u in enemy_slots if u),
        own_slots=own_slots,
        enemy_slots=enemy_slots,
        remembered=tuple(memory),
        objective=objective or Objective(ObjectiveKind.ATTACK),
    )


def test_the_layout_is_fixed():
    """changing this layout means a new STATE_VERSION: datasets and trained models read it"""
    state = view(
        [unit(1, 1, 1, 0.5), None, unit(3, 31, 21)],
        [None, unit(9, 16, 11, 0.25)],
        remembered=[(3, unit(8, 31, 1, 0.75))],
        objective=Objective(ObjectiveKind.ATTACK, 16, 21),
    )
    assert STATE_SIZE == 32
    assert state_vector(state) == [
        *(0.5, -1.0, -1.0),  # own slot 0: hp 0.5 at the playable area's top left
        *(0.0, 0.0, 0.0),  # own slot 1: empty
        *(1.0, 1.0, 1.0),  # own slot 2: full health at the bottom right
        *(0.0, 0.0, 0.0) * 2,  # own slots 3 and 4
        *(0.0, 0.0, 0.0),  # enemy slot 0: empty
        *(0.25, 0.0, 0.0),  # enemy slot 1: in sight at the center
        *(0.0, 0.0, 0.0),  # enemy slot 2
        *(-0.75, 1.0, -1.0),  # enemy slot 3: remembered, minus its last known hp, at its last seen cell
        *(0.0, 0.0, 0.0),  # enemy slot 4
        *(0.0, 1.0),  # the objective
    ]


def test_without_an_objective_position_the_last_two_are_the_squads_center():
    state = view([unit(1, 1, 1), unit(2, 31, 1)])
    assert state_vector(state)[-2:] == [0.0, -1.0]
    assert state_vector(view())[-2:] == [0.0, 0.0]  # no units: the map's center


def test_every_view_gives_32_numbers_in_range():
    rng = random.Random(7)
    for _ in range(500):
        width, height = rng.randint(32, 40), rng.randint(26, 32)

        def anywhere(actor_id, width=width, height=height):
            return unit(actor_id, rng.randint(0, width - 1), rng.randint(0, height - 1), rng.random())

        own = [anywhere(i) if rng.random() < 0.6 else None for i in range(MAX_SQUAD_SIZE)]
        seen = [anywhere(20 + i) if rng.random() < 0.4 else None for i in range(ENEMY_SLOTS)]
        remembered = [
            (i, anywhere(40 + i)) for i in range(ENEMY_SLOTS) if seen[i] is None and rng.random() < 0.5
        ]
        numbers = state_vector(view(own, seen, remembered, width=width, height=height))
        assert len(numbers) == STATE_SIZE and all(-1 <= n <= 1 for n in numbers)


def test_a_slot_keeps_its_place_when_another_empties():
    full = state_vector(view([unit(1, 5, 5), unit(2, 9, 9)]))
    after = state_vector(view([None, unit(2, 9, 9)]))
    assert after[3:6] == full[3:6] and after[0:3] == [0.0, 0.0, 0.0]


def test_a_position_in_the_state_is_where_an_action_with_the_same_numbers_goes():
    state = view([unit(1, 7, 13)])
    _, x, y = state_vector(state)[0:3]
    numbers = encode(SquadAction(SquadVerb.MOVE))
    numbers[16:18] = [x, y]
    move = decode(numbers)
    assert (to_cell(move.x, W), to_cell(move.y, H)) == (7, 13)


def test_a_plain_observation_is_refused():
    with pytest.raises(TypeError, match="encodes a squad's SquadObservation, not Observation"):
        state_vector(Observation(1, W, H, (), ()))
