"""Step 3.5: random battles from a seed, following GeneratorOptions."""

import dataclasses
import math
from collections import Counter, deque

import pytest

from openra_agent.battle.generator import (
    BALANCE_TRIES,
    CLEARANCE,
    GeneratorOptions,
    balanced,
    facing_towards,
    generate,
    separations,
)
from openra_agent.battle.oramap import write_oramap
from openra_agent.battle.scenario import MAX_SQUAD_SIZE, EnemyControl, Scenario, UnitSpec
from openra_agent.battle.terrain import TerrainOptions, blocked_cells, footprint
from openra_agent.battle.units import army_cost
from openra_agent.battle.validate import problems
from openra_agent.squads.objectives import ObjectiveKind

SEEDS = range(300)
SMALL = GeneratorOptions(
    own_count=(1, 5),
    enemy_count=(2, 5),
    width=(24, 26),
    height=(20, 22),
    separation=(8, 12),
    spread=2,
    margin=2,
    roster={"e1": 1, "2tnk": 1},
    enemy_control=EnemyControl.HOLD,
    fog=True,
)
TERRAIN = GeneratorOptions(terrain=TerrainOptions(rivers=(0, 1), lakes=(0, 3), forests=(0, 3), trees=(0, 6)))


def battles(options: GeneratorOptions | None = None, seeds=SEEDS) -> list[Scenario]:
    return [generate(seed, options) for seed in seeds]


def possible_centres(units, spread: int) -> set[tuple[int, int]]:
    """every cell that has all these units within `spread` cells"""
    first = units[0]
    return {
        (x, y)
        for x in range(first.x - spread, first.x + spread + 1)
        for y in range(first.y - spread, first.y + spread + 1)
        if all((u.x - x) ** 2 + (u.y - y) ** 2 <= spread * spread for u in units)
    }


def cost_gap(battle: Scenario) -> float:
    own = army_cost(u.type for u in battle.own)
    return abs(army_cost(u.type for u in battle.enemy) - own) / own


# ---- every battle


def test_the_same_seed_gives_the_same_battle():
    assert battles() == battles()
    assert battles(SMALL, range(20)) == battles(SMALL, range(20))


def test_different_seeds_give_different_battles():
    assert len({(b.width, b.height, b.own, b.enemy) for b in battles()}) == len(SEEDS)


def test_a_fixed_seed_gives_this_battle_on_every_machine():
    # if this fails, generate's sequence of draws has changed
    assert generate(0) == Scenario(
        "gen_0",
        38,
        32,
        [UnitSpec("2tnk", 28, 27, 98), UnitSpec("e1", 26, 26, 98), UnitSpec("jeep", 27, 26, 98)],
        [UnitSpec("e3", 13, 7, 610), UnitSpec("jeep", 17, 5, 610), UnitSpec("2tnk", 13, 6, 610)],
        EnemyControl.HUNT,
        False,
    )


@pytest.mark.parametrize("options", [GeneratorOptions(), SMALL, TERRAIN], ids=["default", "small", "terrain"])
def test_every_battle_is_valid_and_can_be_written_as_a_map(options):
    for battle in battles(options):
        assert problems(battle) == [], battle
        cells = [(u.x, u.y) for u in (*battle.own, *battle.enemy)]
        assert len(cells) == len(set(cells)), battle
        assert {u.squad for u in (*battle.own, *battle.enemy)} == {0}
    assert all(write_oramap(battle) for battle in battles(options, range(30)))


@pytest.mark.parametrize("options", [GeneratorOptions(), SMALL], ids=["default", "small"])
def test_the_options_are_followed(options):
    generated = battles(options)
    for b in generated:
        assert options.width[0] <= b.width <= options.width[1]
        assert options.height[0] <= b.height <= options.height[1]
        assert options.own_count[0] <= len(b.own) <= options.own_count[1]
        assert options.enemy_count[0] <= len(b.enemy) <= options.enemy_count[1]
        assert (b.enemy_control, b.bot, b.fog) == (options.enemy_control, None, options.fog)
        for u in (*b.own, *b.enemy):
            assert u.type in options.roster
            assert options.margin <= u.x <= b.width - 1 - options.margin, (b, u)
            assert options.margin <= u.y <= b.height - 1 - options.margin, (b, u)
        own_centres = possible_centres(b.own, options.spread)
        enemy_centres = possible_centres(b.enemy, options.spread)
        assert own_centres and enemy_centres, b  # each side is within `spread` of one centre
        low, high = options.separation
        assert any(
            low * low <= (ox - ex) ** 2 + (oy - ey) ** 2 <= high * high
            for ox, oy in own_centres
            for ex, ey in enemy_centres
        ), b
    # both ends of every range are reached
    for name, values in [
        ("width", [b.width for b in generated]),
        ("height", [b.height for b in generated]),
        ("own_count", [len(b.own) for b in generated]),
        ("enemy_count", [len(b.enemy) for b in generated]),
    ]:
        assert {min(values), max(values)} == set(getattr(options, name)), name


def test_large_batches_are_quick():
    assert len(battles(GeneratorOptions(), range(2000))) == 2000  # about half a second


def test_types_follow_the_rosters_weights():
    counts = Counter(u.type for b in battles() for u in (*b.own, *b.enemy))
    assert set(counts) == set(GeneratorOptions().roster)
    assert [t for t, _ in counts.most_common(2)] == ["e1", "e3"]  # weights 4 and 2


def test_each_side_faces_the_other():
    for b in battles():
        own_facings, enemy_facings = {u.facing for u in b.own}, {u.facing for u in b.enemy}
        assert len(own_facings) == len(enemy_facings) == 1
        own_facing = own_facings.pop()
        assert enemy_facings.pop() == (own_facing + 512) % 1024
        # the enemy's mean position is within 45 degrees of where we face
        dx = sum(u.x for u in b.enemy) / len(b.enemy) - sum(u.x for u in b.own) / len(b.own)
        dy = sum(u.y for u in b.enemy) / len(b.enemy) - sum(u.y for u in b.own) / len(b.own)
        gap = (facing_towards(dx, dy) - own_facing) % 1024
        assert min(gap, 1024 - gap) <= 128, b
    assert {b.own[0].facing // 256 for b in battles()} == {0, 1, 2, 3}  # the sides meet from every direction


@pytest.mark.parametrize(
    ("dx", "dy", "facing"), [(0, -1, 0), (-1, 0, 256), (0, 1, 512), (1, 0, 768), (1, -1, 896)]
)
def test_facing_towards_uses_openras_compass(dx, dy, facing):
    assert facing_towards(dx, dy) == facing


def test_separations_rounds_distances_like_floats_would():
    rings = separations(20, 15, (16, 24))
    for ring, offsets in rings.items():
        for dx, dy in offsets:
            assert ring == round(math.hypot(dx, dy)) and 16 <= math.hypot(dx, dy) <= 24
            assert abs(dx) <= 20 and abs(dy) <= 15
    assert max(rings) == 24  # (20, 13) is about 23.9, rounded up


# ---- enemy control


@pytest.mark.parametrize(
    ("control", "expected"),
    [
        (EnemyControl.HOLD, (EnemyControl.HOLD, None)),
        ("hold", (EnemyControl.HOLD, None)),
        ("hunt", (EnemyControl.HUNT, None)),
        ("bot:rush", (EnemyControl.BOT, "rush")),
    ],
)
def test_the_enemy_control_can_be_given_as_text(control, expected):
    battle = generate(1, GeneratorOptions(enemy_control=control))
    assert (battle.enemy_control, battle.bot) == expected
    assert battle.own == generate(1).own  # the control draws nothing


@pytest.mark.parametrize(
    ("control", "expected"),
    [
        (EnemyControl.BOT, "a bot needs its type: write bot:<type>, e.g. bot:normal"),
        ("bot:nobody", "enemy control 'bot:nobody' must be hunt, hold or bot:<type>"),
        ("attack", "enemy control 'attack' must be"),
    ],
)
def test_a_bad_control_is_refused(control, expected):
    with pytest.raises(ValueError, match=expected):
        GeneratorOptions(enemy_control=control)


# ---- bad options


def test_bad_options_list_every_problem():
    with pytest.raises(ValueError) as error:
        GeneratorOptions(
            own_count=(4, 2),
            enemy_count=(0, 40),
            roster={"e1": 1, "tank": 1, "e3": 0},
            fog="yes",
        )
    lines = str(error.value).splitlines()
    assert lines[0] == "bad generator options:"
    for expected in [
        "- roster: unknown unit types 'tank' (known: battle/units.py COSTS)",
        "- roster: weights must be numbers above 0, not for 'e3'",
        "- fog: 'yes' must be true or false",
        "- own_count: the minimum 4 is above the maximum 2",
        "- enemy_count: each side needs at least 1 unit, not 0",
        "- enemy_count: 40 units don't fit on the 29 cells within spread 3",
        (
            f"- enemy_count: 40 units is more than one squad holds ({MAX_SQUAD_SIZE}); every unit is in squad 0 "
            "until the generator makes squads"
        ),
    ]:
        assert expected in lines


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"separation": (25, 30), "width": (32, 32), "height": (26, 26)}, "fit on the smallest map, 32x26"),
        ({"separation": (6, 10)}, "must be above twice the spread"),
        ({"width": (12, 40)}, "width: the minimum 12 is below 13"),
        ({"roster": {}}, "roster: {} must map at least one unit type to its weight"),
        ({"margin": 0}, "margin: 0 must be a whole number, at least 1"),
        ({"spread": -1}, "spread: -1 must be a whole number, at least 0"),
        ({"own_count": (1, "3")}, r"own_count must be a \(min, max\) pair of whole numbers, not \(1, '3'\)"),
        ({"own_count": (6, 6)}, "more than one squad holds"),
        ({"roster": {"harv": 1}}, "unknown unit types 'harv'"),  # no cost, so it can't be balanced
        ({"terrain": {"lakes": (1, 1)}}, "terrain: .* must be a TerrainOptions"),
        ({"mirror": 1}, "mirror: 1 must be true or false"),
    ],
)
def test_options_that_cant_work_are_refused(options, expected):
    with pytest.raises(ValueError, match=expected):
        GeneratorOptions(**options)


def test_a_separation_that_only_just_fits_the_smallest_map_is_allowed():
    # on 32x26 with margin 3 and spread 3, centres can be at most (19, 13) apart, about 23.02 cells
    options = GeneratorOptions(separation=(22, 23), width=(32, 32), height=(26, 26))
    assert all(problems(battle) == [] for battle in battles(options, range(20)))
    with pytest.raises(ValueError, match="smallest map"):
        GeneratorOptions(separation=(24, 24), width=(32, 40), height=(26, 32))  # fits only on bigger maps


def test_lists_become_tuples_and_the_roster_is_copied():
    roster = {"e1": 1}
    options = GeneratorOptions(own_count=[2, 3], width=[30, 30], roster=roster)
    roster["2tnk"] = 5
    assert options.own_count == (2, 3) and options.width == (30, 30) and options.roster == {"e1": 1}


# ---- balance


def test_without_balance_some_armies_are_far_apart():
    # so the tests below show balancing doing something
    assert max(cost_gap(b) for b in battles()) > 1


@pytest.mark.parametrize(("count", "balance"), [(3, 0.3), (3, 0.1), (5, 0.3), (5, 0.1)])
def test_every_balanced_battle_is_within_the_limit(count, balance):
    options = GeneratorOptions(own_count=(count, count), enemy_count=(count, count), balance=balance)
    for b in battles(options):
        assert len(b.own) == len(b.enemy) == count
        assert cost_gap(b) <= balance + 1e-12, b


def test_balanced_armies_still_vary():
    options = GeneratorOptions(balance=0.1)
    enemies = {tuple(sorted(u.type for u in b.enemy)) for b in battles(options)}
    assert len(enemies) > 20


def test_balance_with_a_range_of_counts_redraws_the_count_too():
    options = GeneratorOptions(own_count=(1, 1), enemy_count=(1, 5), roster={"e1": 1, "2tnk": 1}, balance=0)
    for b in battles(options, range(100)):
        assert army_cost(u.type for u in b.enemy) == army_cost(u.type for u in b.own)


def test_a_balanced_battle_repeats_exactly():
    options = GeneratorOptions(own_count=(4, 4), enemy_count=(4, 4), balance=0.2)
    assert battles(options, range(50)) == battles(options, range(50))


@pytest.mark.parametrize(
    ("own", "enemy", "balance", "expected"),
    [
        (1000, 1300, 0.3, True),
        (1000, 700, 0.3, True),
        (1000, 1301, 0.3, False),
        (100, 100, 0, True),
        (100, 150, 0, False),
    ],
)
def test_the_limit_includes_its_ends(own, enemy, balance, expected):
    assert balanced(own, enemy, balance) is expected


def test_an_impossible_balance_stops_at_once_with_a_clear_error():
    options = GeneratorOptions(own_count=(1, 1), enemy_count=(5, 5), roster={"e1": 1}, balance=0.1)
    with pytest.raises(ValueError) as error:
        generate(0, options)
    assert str(error.value) == (
        "gen_0: can't balance the armies: ours (1 unit) costs 100, and the closest the enemy's 5 units can cost "
        "is 500, 400 more, beyond balance 0.1 (10% of ours is 10)"
    )


def test_a_possible_but_unlikely_balance_gives_up_with_a_clear_error():
    # ours is almost surely 2 e1 (200), and only a dog (200) matches it, drawn about once in a million
    options = GeneratorOptions(own_count=(2, 2), enemy_count=(1, 1), roster={"e1": 1, "dog": 1e-6}, balance=0)
    with pytest.raises(ValueError, match=f"in {BALANCE_TRIES} draws; one exists"):
        generate(0, options)


@pytest.mark.parametrize("balance", [-0.1, float("inf"), float("nan"), "0.3", True])
def test_a_bad_balance_is_refused(balance):
    with pytest.raises(ValueError, match="balance: .* must be None or a number at least 0"):
        GeneratorOptions(balance=balance)


# ---- mirror


def test_mirror_gives_the_enemy_our_types_in_order():
    options = GeneratorOptions(own_count=(2, 3), enemy_count=(2, 5), mirror=True)
    for b in battles(options):
        own = [u.type for u in b.own]
        assert [u.type for u in b.enemy] == [own[i % len(own)] for i in range(len(b.enemy))]


def test_mirror_with_balance_redraws_the_count_and_a_fixed_count_can_be_impossible():
    options = GeneratorOptions(own_count=(2, 4), enemy_count=(1, 5), mirror=True, balance=0)
    for b in battles(options, range(100)):
        assert [u.type for u in b.enemy] == [u.type for u in b.own]  # the only count with the same cost
    fixed = GeneratorOptions(own_count=(2, 2), enemy_count=(3, 3), mirror=True, balance=0.2)
    with pytest.raises(ValueError, match="can't balance the armies"):
        generate(0, fixed)


# ---- terrain


def test_no_terrain_unless_asked():
    assert all(b.trees == () and b.water == () for b in battles())


def test_terrain_keeps_clear_of_both_sides_and_leaves_a_path_between_them():
    with_terrain = 0
    for b in battles(TERRAIN):
        blocked = set(b.water) | {cell for tree in b.trees for cell in blocked_cells(tree)}
        covered = set(b.water) | {cell for tree in b.trees for cell in footprint(tree)}
        with_terrain += bool(covered)
        for x, y in covered:
            assert all((u.x - x) ** 2 + (u.y - y) ** 2 > CLEARANCE**2 for u in (*b.own, *b.enemy)), b
        start, goal = (b.own[0].x, b.own[0].y), (b.enemy[0].x, b.enemy[0].y)
        seen, queue = {start}, deque([start])
        while queue:
            x, y = queue.popleft()
            for cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                inside = 1 <= cell[0] <= b.width - 2 and 1 <= cell[1] <= b.height - 2
                if inside and cell not in seen and cell not in blocked:
                    seen.add(cell)
                    queue.append(cell)
        assert goal in seen, b
    assert with_terrain > 250


def test_terrain_draws_after_the_armies():
    plain = generate(4)
    rough = generate(4, TERRAIN)
    assert (rough.width, rough.height, rough.own, rough.enemy) == (
        plain.width,
        plain.height,
        plain.own,
        plain.enemy,
    )


def test_too_much_terrain_names_the_battle():
    options = GeneratorOptions(terrain=TerrainOptions(lakes=(20, 20), lake_size=(40, 40)))
    with pytest.raises(ValueError, match=r"^gen_3: no room for lake \d+ of 20"):
        generate(3, options)


# ---- objectives (C5)


def test_no_objective_hint_gives_no_objectives():
    assert all(b.objectives == () for b in battles(seeds=range(20)))


@pytest.mark.parametrize("hint", [0, 3])
def test_the_objective_is_squad_0s_attack_within_hint_cells_of_the_enemys_centre(hint):
    options = GeneratorOptions(spread=2, objective_hint=hint)
    exact = battles(dataclasses.replace(options, objective_hint=0), range(100))
    moved = 0
    for battle, at_centre in zip(battles(options, range(100)), exact, strict=True):
        (objective,) = battle.objectives
        assert objective.kind is ObjectiveKind.ATTACK and problems(battle) == []
        centres = possible_centres(battle.enemy, 2)
        assert any((objective.x - x) ** 2 + (objective.y - y) ** 2 <= hint * hint for x, y in centres)
        moved += objective != at_centre.objectives[0]
    assert (moved > 50) == (hint > 0)  # a hint moves it off the centre in most battles


def test_the_objective_draws_after_everything_else():
    for seed in range(20):
        plain = generate(seed, TERRAIN)
        hinted = generate(seed, dataclasses.replace(TERRAIN, objective_hint=3))
        assert dataclasses.replace(hinted, objectives=()) == plain


@pytest.mark.parametrize("hint", [-1, 1.5, True])
def test_a_bad_objective_hint_is_refused(hint):
    with pytest.raises(
        ValueError, match="objective_hint: .* must be None or a whole number of cells, at least 0"
    ):
        GeneratorOptions(objective_hint=hint)
