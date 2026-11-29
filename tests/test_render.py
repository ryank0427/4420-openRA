"""Step 7.1 (C15): a squad's view drawn as the whole map and as a tactical view around the squad."""

import pytest

from openra_agent.battle.scenario import MAX_SQUAD_SIZE, TreeSpec
from openra_agent.battle.terrain import Terrain, blocked_cells
from openra_agent.core.types import Observation, Unit
from openra_agent.render.views import (
    ENEMY,
    ENEMY_HEALTH,
    GROUND,
    IMAGE_SIZE,
    MAP_VIEW,
    OBJECTIVE,
    OFF_MAP,
    OWN,
    OWN_HEALTH,
    TACTICAL_CELLS,
    TACTICAL_VIEW,
    TREE,
    WATER,
    ViewSpec,
    frame,
    render,
)
from openra_agent.squads.objectives import Objective, ObjectiveKind
from openra_agent.squads.observation import RememberedEnemy, SquadObservation
from openra_agent.squads.tracker import ENEMY_SLOTS


def unit(actor_id, x, y, unit_type="e1", hp=1.0):
    return Unit(actor_id, unit_type, x, y, hp, 5.0, False)


def view(own=(), enemy=(), remembered=(), width=40, height=40, terrain=None, objective=None):
    """remembered gives (slot, unit)"""
    own_slots = tuple(own) + (None,) * (MAX_SQUAD_SIZE - len(own))
    enemy_slots = tuple(enemy[:ENEMY_SLOTS]) + (None,) * (ENEMY_SLOTS - len(enemy[:ENEMY_SLOTS]))
    memory = [None] * ENEMY_SLOTS
    for slot, seen in remembered:
        memory[slot] = RememberedEnemy(seen, 3)
    return SquadObservation(
        1,
        width,
        height,
        tuple(own),
        tuple(enemy),
        own_slots=own_slots,
        enemy_slots=enemy_slots,
        remembered=tuple(memory),
        terrain=terrain or Terrain(),
        objective=objective or Objective(ObjectiveKind.ATTACK),
    )


def pixel_at(image, spec, state, x, y, dx=0.0, dy=0.0):
    """the colour at a cell's center, moved by dx, dy cells"""
    px, py = frame(state, spec).center(x, y)
    scale = frame(state, spec).scale
    return image.getpixel((round(px + dx * scale), round(py + dy * scale)))


def test_both_views_are_256_pixel_squares():
    state = view([unit(1, 5, 5)])
    for spec in (MAP_VIEW, TACTICAL_VIEW):
        image = render(state, spec)
        assert image.size == (IMAGE_SIZE, IMAGE_SIZE) and image.mode == "RGB"


def test_our_units_are_blue_and_enemies_red_where_they_stand():
    state = view([unit(1, 5, 6)], [unit(9, 30, 20)])
    image = render(state, MAP_VIEW)
    assert pixel_at(image, MAP_VIEW, state, 5, 6) == OWN
    assert pixel_at(image, MAP_VIEW, state, 30, 20) == ENEMY
    assert pixel_at(image, MAP_VIEW, state, 20, 30) == GROUND


def test_infantry_are_circles_and_vehicles_squares():
    tactical = TACTICAL_VIEW  # big enough for the corners to tell them apart
    state = view([unit(1, 10, 10, "e1"), unit(2, 14, 10, "1tnk")])
    image = render(state, tactical)
    corner = 0.4  # cells from the center, towards a corner of the shape's box
    assert (
        pixel_at(image, tactical, state, 10, 10, corner, corner) == GROUND
    )  # a circle misses its box's corner
    assert pixel_at(image, tactical, state, 14, 10, corner, corner) == OWN


def test_a_non_square_map_keeps_its_shape_with_gray_margins():
    state = view([unit(1, 5, 5)], width=40, height=20)
    image = render(state, MAP_VIEW)
    assert image.getpixel((128, 5)) == OFF_MAP and image.getpixel((128, 250)) == OFF_MAP  # above and below
    assert image.getpixel((2, 128)) == GROUND and image.getpixel((253, 128)) == GROUND  # the full width
    assert frame(state, MAP_VIEW).scale == IMAGE_SIZE / 40


def test_a_remembered_enemy_is_hollow_red_at_its_last_seen_cell():
    state = view([unit(1, 15, 12)], remembered=[(2, unit(9, 20, 12, "1tnk"))])
    image = render(state, TACTICAL_VIEW)
    assert pixel_at(image, TACTICAL_VIEW, state, 20, 12) == GROUND  # hollow
    assert ENEMY in {
        pixel_at(image, TACTICAL_VIEW, state, 20, 12, dx, 0) for dx in (0.38, 0.42, 0.45)
    }  # outline


def test_trees_and_water_are_drawn_on_their_cells():
    tree = TreeSpec("t01", 10, 10)
    terrain = Terrain((tree,), ((25, 25), (26, 25)))
    state = view([unit(1, 5, 5)], terrain=terrain)
    image = render(state, MAP_VIEW)
    for x, y in blocked_cells(tree):
        assert pixel_at(image, MAP_VIEW, state, x, y) == TREE
    assert (
        pixel_at(image, MAP_VIEW, state, 25, 25) == WATER
        and pixel_at(image, MAP_VIEW, state, 26, 25) == WATER
    )


def test_the_objective_is_a_ring_and_an_objective_without_a_position_isnt_drawn():
    state = view([unit(1, 5, 5)], objective=Objective(ObjectiveKind.ATTACK, 30, 30))
    image = render(state, MAP_VIEW)
    assert pixel_at(image, MAP_VIEW, state, 30, 30) == GROUND  # a ring, not a disc
    colours = {pixel_at(image, MAP_VIEW, state, 30, 30, dx, 0) for dx in (1.3, 1.4, 1.5, 1.6)}
    assert OBJECTIVE in colours
    plain = render(view([unit(1, 5, 5)]), MAP_VIEW)
    assert OBJECTIVE not in {colour for _, colour in plain.getcolors(256 * 256)}


def test_health_bars_differ_for_ours_and_the_enemys_and_shrink_with_health():
    state = view([unit(1, 10, 10, hp=1.0)], [unit(9, 14, 10, hp=1.0)])
    image = render(state, TACTICAL_VIEW)
    colours = {colour for _, colour in image.getcolors(256 * 256)}
    assert OWN_HEALTH in colours and ENEMY_HEALTH in colours

    def green(hp):
        drawn = render(view([unit(1, 10, 10, hp=hp)]), TACTICAL_VIEW)
        return {colour: count for count, colour in drawn.getcolors(256 * 256)}.get(OWN_HEALTH, 0)

    assert green(1.0) > green(0.5) > green(0.1) > 0


def test_the_tactical_view_is_centered_on_the_squad_and_shows_24_cells():
    state = view([unit(1, 30, 30), unit(2, 32, 30)], [unit(9, 31, 25)], width=40, height=40)
    image = render(state, TACTICAL_VIEW)
    assert frame(state, TACTICAL_VIEW).scale == IMAGE_SIZE / TACTICAL_CELLS
    px, py = frame(state, TACTICAL_VIEW).center(31, 30)  # between the two units
    assert abs(px - 128) <= 6 and abs(py - 128) <= 6
    assert image.getpixel((250, 250)) == OFF_MAP  # past the map's corner at 40, 40
    assert pixel_at(image, TACTICAL_VIEW, state, 31, 25) == ENEMY


def test_with_no_units_the_tactical_view_shows_the_maps_center():
    state = view([], width=40, height=30)
    assert frame(state, TACTICAL_VIEW).pixel(20, 15) == (128, 128)


def test_the_same_view_always_draws_the_same_image():
    state = view([unit(1, 5, 5), unit(2, 6, 5, "jeep", 0.4)], [unit(9, 20, 20)], [(1, unit(8, 25, 25))])
    for spec in (MAP_VIEW, TACTICAL_VIEW):
        assert render(state, spec).tobytes() == render(state, spec).tobytes()


def test_a_plain_observation_is_refused():
    with pytest.raises(TypeError, match="draws a squad's SquadObservation, not Observation"):
        render(Observation(1, 40, 40, (), ()), MAP_VIEW)


def test_a_view_spec_can_change_the_size():
    assert render(view([unit(1, 5, 5)]), ViewSpec("small", size=64)).size == (64, 64)
