"""Step 3.3: scenarios saved to and loaded from preset files."""

import pytest

from openra_agent.battle import presets
from openra_agent.battle.examples import small_battle
from openra_agent.battle.presets import (
    PRESETS_DIR,
    PresetError,
    load_preset,
    preset_names,
    preset_path,
    save_preset,
)
from openra_agent.battle.scenario import EnemyControl, Scenario, TreeSpec, UnitSpec
from openra_agent.battle.validate import ScenarioError, problems
from openra_agent.squads.objectives import Objective, ObjectiveKind

HAND_WRITTEN = Scenario(
    "hand_written",
    20,
    12,
    [UnitSpec("e1", 3, 5, facing=0), UnitSpec("1tnk", 4, 6)],
    [UnitSpec("e3", 15, 5, facing=256), UnitSpec("harv", 16, 6)],
    EnemyControl.HOLD,
    fog=True,
)
EVERYTHING = Scenario(
    "everything",
    32,
    24,
    [UnitSpec("e1", 3, 5, facing=768), UnitSpec("e3", 4, 6, squad=1), UnitSpec("2tnk", 5, 7, squad=1)],
    [UnitSpec("e1", 28, 18), UnitSpec("e1", 27, 19)],
    EnemyControl.BOT,
    fog=True,
    trees=[TreeSpec("t01", 12, 4), TreeSpec("t08", 20, 10)],
    water=[(16, 1), (16, 2), (16, 3)],
    bot="normal",
    objectives=[Objective(ObjectiveKind.ATTACK, 28, 18), Objective(ObjectiveKind.DEFEND)],
)
VALID = """\
width: 20
height: 12
own:
  - {type: e1, x: 3, y: 5}
enemy:
  - {type: e3, x: 15, y: 5}
"""
PRESETS = ["armor_vs_rockets", "chokepoint", "fog_search", "outnumbered_3v4_hunt", "rifle_3v3_triangle"]


def write(tmp_path, text: str, name: str = "p.yaml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ---- saving, then loading


@pytest.mark.parametrize(
    "scenario",
    [HAND_WRITTEN, EVERYTHING, small_battle(5), small_battle(6, fog=True, enemy_control=EnemyControl.HOLD)],
    ids=["hand-written", "every field", "small_battle", "small_battle, fog and hold"],
)
def test_a_saved_preset_loads_as_the_original(tmp_path, scenario):
    path = save_preset(scenario, tmp_path / "saved.yaml", "a description")
    assert path == tmp_path / "saved.yaml"
    assert load_preset(path) == scenario


def test_a_saved_preset_reads_like_a_hand_written_one(tmp_path):
    text = save_preset(HAND_WRITTEN, tmp_path / "saved.yaml", "Two against two.").read_text(encoding="utf-8")
    assert text == (
        "name: hand_written\n"
        "description: Two against two.\n"
        "width: 20\n"
        "height: 12\n"
        "enemy_control: hold\n"
        "fog: true\n"
        "own:\n"
        "- {type: e1, x: 3, y: 5, facing: 0}\n"
        "- {type: 1tnk, x: 4, y: 6}\n"
        "enemy:\n"
        "- {type: e3, x: 15, y: 5, facing: 256}\n"
        "- {type: harv, x: 16, y: 6}\n"
    )


def test_optional_fields_are_written_only_when_set(tmp_path):
    plain = save_preset(HAND_WRITTEN, tmp_path / "plain.yaml").read_text(encoding="utf-8")
    assert not any(key in plain for key in ("description:", "objectives:", "trees:", "water:", "squad:"))
    full = save_preset(EVERYTHING, tmp_path / "full.yaml").read_text(encoding="utf-8")
    assert "objectives:\n- {kind: attack, x: 28, y: 18}\n- {kind: defend}\n" in full
    assert "enemy_control: bot:normal\n" in full
    assert "trees:\n- {type: t01, x: 12, y: 4}\n" in full and "water:\n- [16, 1]\n" in full
    assert "- {type: e3, x: 4, y: 6, squad: 1}\n" in full


def test_the_description_stays_in_the_file(tmp_path):
    path = save_preset(HAND_WRITTEN, tmp_path / "saved.yaml", "kept here")
    assert "description: kept here\n" in path.read_text(encoding="utf-8")
    assert load_preset(path) == HAND_WRITTEN  # a Scenario has no description
    with pytest.raises(TypeError, match="description must be text"):
        save_preset(HAND_WRITTEN, tmp_path / "other.yaml", ["not", "text"])


def test_presets_load_and_save_by_name_in_the_presets_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(presets, "PRESETS_DIR", tmp_path / "scenarios")
    assert save_preset(HAND_WRITTEN, "frozen") == tmp_path / "scenarios" / "frozen.yaml"
    assert load_preset("frozen") == HAND_WRITTEN
    assert preset_names() == ["frozen"]


def test_saving_never_replaces_a_file_unless_told_to(tmp_path):
    path = save_preset(HAND_WRITTEN, tmp_path / "saved.yaml")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        save_preset(EVERYTHING, path)
    assert load_preset(path) == HAND_WRITTEN
    save_preset(EVERYTHING, path, overwrite=True)
    assert load_preset(path) == EVERYTHING


def test_an_invalid_battle_is_not_saved(tmp_path):
    with pytest.raises(ScenarioError, match="each side needs at least one unit"):
        save_preset(Scenario("lonely", 20, 12, [UnitSpec("e1", 3, 5)]), tmp_path / "saved.yaml")
    assert not (tmp_path / "saved.yaml").exists()


def test_saving_makes_the_folder(tmp_path):
    assert save_preset(HAND_WRITTEN, tmp_path / "a" / "b" / "saved.yml").is_file()


# ---- the project's presets


@pytest.mark.parametrize("name", PRESETS)
def test_the_projects_presets_load_and_are_valid(name):
    scenario = load_preset(name)
    assert scenario.name == name and problems(scenario) == []


def test_every_file_in_the_presets_folder_is_a_preset_that_loads():
    assert preset_names() == PRESETS
    for path in PRESETS_DIR.iterdir():
        assert path.suffix == ".yaml", path  # .yml files would be missed by name
        load_preset(path)


def test_the_presets_are_the_battles_they_describe():
    armor = load_preset("armor_vs_rockets")
    assert [u.type for u in armor.own] == ["2tnk", "e1", "e1"] and [u.type for u in armor.enemy] == ["e3"] * 3
    assert armor.enemy_control is EnemyControl.HUNT
    outnumbered = load_preset("outnumbered_3v4_hunt")
    assert (len(outnumbered.own), len(outnumbered.enemy)) == (3, 4)
    triangle = load_preset("rifle_3v3_triangle")
    assert {u.type for u in (*triangle.own, *triangle.enemy)} == {"e1"}
    assert triangle.enemy_control is EnemyControl.HOLD
    mirrored = sorted((31 - u.x, u.y) for u in triangle.own)
    assert mirrored == sorted((u.x, u.y) for u in triangle.enemy)
    chokepoint = load_preset("chokepoint")
    gap = {y for y in range(1, 25)} - {y for x, y in chokepoint.water if x == 17}
    assert {x for x, _ in chokepoint.water} == {17, 18} and gap == {11, 12, 13, 14}
    fog_search = load_preset("fog_search")
    assert fog_search.fog and [t.type for t in fog_search.trees] == ["tc05", "t01", "t06"]


# ---- names and paths


def test_a_name_means_the_presets_folder_and_a_yaml_path_means_itself(tmp_path):
    assert preset_path("chokepoint") == PRESETS_DIR / "chokepoint.yaml"
    assert preset_path(tmp_path / "x.yml") == tmp_path / "x.yml"
    assert preset_path(str(tmp_path / "x.yaml")) == tmp_path / "x.yaml"


@pytest.mark.parametrize("name", ["../outside", "a/b", "with space", "", "x.txt"])
def test_a_name_that_is_neither_a_preset_nor_a_yaml_path_is_refused(name):
    with pytest.raises(ValueError, match="is not the name of a preset"):
        load_preset(name)
    with pytest.raises(ValueError, match="is not the name of a preset"):
        save_preset(HAND_WRITTEN, name)


# ---- what's wrong with a bad file


def test_a_name_and_the_optional_keys_default(tmp_path):
    scenario = load_preset(write(tmp_path, VALID, "from_file.yaml"))
    assert scenario == Scenario("from_file", 20, 12, [UnitSpec("e1", 3, 5)], [UnitSpec("e3", 15, 5)])


def test_a_missing_preset_names_where_it_looked_and_what_exists(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_preset("no_such_battle")
    message = str(error.value)
    assert f"no preset {PRESETS_DIR / 'no_such_battle.yaml'}" in message
    assert ", ".join(PRESETS) in message
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        load_preset(tmp_path / "missing.yaml")


def test_broken_yaml_is_a_clear_error(tmp_path):
    path = write(tmp_path, "width: 20\nown: [{type: e1, x: 3\n")
    with pytest.raises(PresetError, match=r"^bad preset .*p\.yaml:\n- it isn't valid YAML") as error:
        load_preset(path)
    assert error.value.path == path


@pytest.mark.parametrize("text", ["", "- just\n- a list\n", "42\n"])
def test_a_file_that_isnt_a_mapping_is_a_clear_error(tmp_path, text):
    with pytest.raises(PresetError, match="it must hold a mapping"):
        load_preset(write(tmp_path, text))


def test_every_problem_with_the_files_shape_is_listed(tmp_path):
    text = (
        "fogg: true\n"
        "width: 20\n"
        "description: [not, text]\n"
        "own:\n"
        "  - {type: e1, x: 3, y: 5, hp: 50}\n"
        "  - {type: e1, x: 4}\n"
        "  - e1\n"
        "enemy: {type: e3, x: 15, y: 5}\n"
        "trees:\n"
        "  - {type: t01, x: 10}\n"
        "  - t01\n"
        "water: [[1, 2, 3], 4]\n"
    )
    with pytest.raises(PresetError) as error:
        load_preset(write(tmp_path, text))
    assert error.value.problems == [
        "unknown key 'fogg'",
        "missing key 'height'",
        "description must be text",
        "own[0]: unknown key 'hp'",
        "own[1]: missing key 'y'",
        "own[2] must be a unit such as {type: e1, x: 3, y: 5}, not 'e1'",
        "enemy must be a list of units such as {type: e1, x: 3, y: 5}",
        "trees[0]: missing key 'y'",
        "trees[1] must be a tree such as {type: t01, x: 10, y: 8}, not 't01'",
        "water[0] must be a cell such as [17, 4], not [1, 2, 3]",
        "water[1] must be a cell such as [17, 4], not 4",
    ]


def test_the_validator_runs_on_every_load_and_lists_every_problem(tmp_path):
    text = (
        "name: bad name\n"
        "width: 20\n"
        "height: 12\n"
        "enemy_control: bot\n"
        "fog: maybe\n"
        "own:\n"
        "  - {type: tank, x: 0, y: 5}\n"
        "  - {type: e1, x: 4, y: 5}\n"
        "enemy:\n"
        "  - {type: e3, x: 4, y: 5, facing: 2000}\n"
    )
    with pytest.raises(PresetError) as error:
        load_preset(write(tmp_path, text))
    as_written = Scenario(
        "bad name",
        20,
        12,
        [UnitSpec("tank", 0, 5), UnitSpec("e1", 4, 5)],
        [UnitSpec("e3", 4, 5, facing=2000)],
        "bot",
        "maybe",
    )
    assert error.value.problems == problems(as_written)  # the validator's own words
    assert len(error.value.problems) == 7 and isinstance(error.value, ValueError)


def test_a_bot_and_a_bad_control_read_from_their_text(tmp_path):
    bot = VALID + "enemy_control: bot:rush\n"
    scenario = load_preset(write(tmp_path, bot))
    assert (scenario.enemy_control, scenario.bot) == (EnemyControl.BOT, "rush")
    with pytest.raises(PresetError, match="enemy_control 'bot:nobody' must be one of"):
        load_preset(write(tmp_path, VALID + "enemy_control: bot:nobody\n", "bad.yaml"))


def test_objectives_read_from_the_file_and_bad_ones_are_listed(tmp_path):
    good = VALID + "objectives:\n  - {kind: scout, x: 10, y: 6}\n"
    assert load_preset(write(tmp_path, good)).objectives == (Objective(ObjectiveKind.SCOUT, 10, 6),)
    bad = (
        VALID
        + "objectives:\n  - {kind: charge}\n  - {kind: attack, x: 3}\n  - {x: 1, y: 1, z: 0}\n  - attack\n"
    )
    with pytest.raises(PresetError) as error:
        load_preset(write(tmp_path, bad, "bad.yaml"))
    assert error.value.problems == [
        "objectives[0]: kind 'charge' must be one of: attack, defend, scout, regroup, retreat",
        "objectives[1]: give both x and y, or neither for an objective with no position",
        "objectives[2]: unknown key 'z'",
        "objectives[2]: missing key 'kind'",
        "objectives[3] must be an objective such as {kind: attack, x: 30, y: 20}, not 'attack'",
    ]
    with pytest.raises(PresetError, match="objectives must be a list of objectives"):
        load_preset(write(tmp_path, VALID + "objectives: attack\n", "flat.yaml"))


def test_an_objective_off_the_playable_area_is_refused_on_load(tmp_path):
    text = VALID + "objectives:\n  - {kind: attack, x: 19, y: 5}\n"
    with pytest.raises(
        PresetError, match=r"objectives\[0\] at \(19,5\) is outside the playable area, x 1-18"
    ):
        load_preset(write(tmp_path, text))
