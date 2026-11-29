"""Step 5.1: suites saved to and loaded from their folders."""

import dataclasses

import pytest
from fake_game import FakeGame

from openra_agent.agents.attack_nearest import AttackNearest
from openra_agent.battle.examples import small_battle
from openra_agent.battle.generator import generate
from openra_agent.battle.presets import load_preset
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec
from openra_agent.core.interfaces import CommandsCodec
from openra_agent.core.runner import run_episode
from openra_agent.eval import suite as suite_module
from openra_agent.eval.suite import (
    SUITES_DIR,
    Suite,
    SuiteError,
    load_suite,
    save_suite,
    suite_names,
    suite_path,
    suite_problems,
    validate_suite,
)
from openra_agent.squads.objectives import Objective, ObjectiveKind

SMALL = Suite(
    "small",
    [small_battle(1), small_battle(2, fog=True, enemy_control=EnemyControl.HOLD)],
    max_steps=200,
    ticks_per_step=10,
    description="Two small battles.",
)
SHIPPED = ["eval_v1", "generated_20", "presets", "tune_v1", "val_v1"]  # the mixes are tested in test_mixes.py

# how the suites in configs/suites/ were made; save each with save_suite(suite, overwrite=True) to rebuild them
SHIPPED_MAX_STEPS = 500  # runner.max_steps in configs/default.yaml when the shipped suites were made
SHIPPED_TICKS_PER_STEP = 10  # runner.ticks_per_step in configs/default.yaml, likewise
PRESETS_SUITE = ("armor_vs_rockets", "chokepoint", "fog_search", "outnumbered_3v4_hunt", "rifle_3v3_triangle")
GENERATED_SEEDS = range(20)


def shipped_suites() -> tuple[Suite, ...]:
    return (
        Suite(
            "presets",
            tuple(load_preset(name) for name in PRESETS_SUITE),
            SHIPPED_MAX_STEPS,
            SHIPPED_TICKS_PER_STEP,
            description="the five presets in configs/scenarios/",
        ),
        Suite(
            f"generated_{len(GENERATED_SEEDS)}",
            tuple(generate(seed) for seed in GENERATED_SEEDS),
            SHIPPED_MAX_STEPS,
            SHIPPED_TICKS_PER_STEP,
            description=(
                f"generate(seed) with default options, seeds {GENERATED_SEEDS.start}-{GENERATED_SEEDS.stop - 1}: "
                "3 v 3, enemy hunts, no fog or terrain"
            ),
        ),
    )


def saved(tmp_path, suite: Suite = SMALL):
    return save_suite(suite, tmp_path / suite.name)


def rewrite(path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def problems_loading(folder) -> list[str]:
    with pytest.raises(SuiteError) as error:
        load_suite(folder)
    return error.value.problems


# ---- saving, then loading


@pytest.mark.parametrize(
    "suite", [SMALL, *shipped_suites()], ids=["small", *(s.name for s in shipped_suites())]
)
def test_a_saved_suite_loads_as_the_original(tmp_path, suite):
    folder = saved(tmp_path, suite)
    assert folder == tmp_path / suite.name
    assert load_suite(folder) == suite


def test_a_saved_suite_is_an_index_and_a_copy_of_each_scenario(tmp_path):
    folder = saved(tmp_path)
    assert sorted(path.name for path in folder.iterdir()) == ["scenarios", "suite.yaml"]
    assert sorted(path.name for path in (folder / "scenarios").iterdir()) == ["small_1.yaml", "small_2.yaml"]
    assert load_preset(folder / "scenarios" / "small_2.yaml") == SMALL.scenarios[1]


def test_a_saved_index_reads_like_a_hand_written_one(tmp_path):
    text = (saved(tmp_path) / "suite.yaml").read_text(encoding="utf-8")
    assert text == (
        "name: small\n"
        "description: Two small battles.\n"
        "max_steps: 200\n"
        "ticks_per_step: 10\n"
        f"fingerprint: {SMALL.fingerprint}\n"
        "scenarios:\n"
        "- small_1\n"
        "- small_2\n"
    )
    assert "\r" not in text


def test_suites_load_and_save_by_name_in_the_suites_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(suite_module, "SUITES_DIR", tmp_path / "suites")
    assert save_suite(SMALL) == tmp_path / "suites" / "small"
    assert save_suite(SMALL, "other_name") == tmp_path / "suites" / "other_name"
    assert load_suite("small") == SMALL
    assert suite_names() == ["other_name", "small"]


def test_saving_never_replaces_a_suite_unless_told_to(tmp_path):
    folder = saved(tmp_path)
    one = dataclasses.replace(SMALL, scenarios=[small_battle(3)])
    with pytest.raises(FileExistsError, match="overwrite=True"):
        save_suite(one, folder)
    assert load_suite(folder) == SMALL
    save_suite(one, folder, overwrite=True)
    assert load_suite(folder) == one  # the old scenario files are gone, not left over as unlisted


def test_overwriting_removes_only_the_files_a_suite_writes(tmp_path):
    folder = saved(tmp_path)
    (folder / "notes.txt").write_text("mine", encoding="utf-8")
    (folder / "scenarios" / "readme.md").write_text("mine", encoding="utf-8")
    save_suite(SMALL, folder, overwrite=True)
    assert (folder / "notes.txt").is_file() and (folder / "scenarios" / "readme.md").is_file()
    assert load_suite(folder) == SMALL


def test_an_invalid_suite_is_not_saved(tmp_path):
    empty = Suite("empty", [], max_steps=200, ticks_per_step=10)
    with pytest.raises(SuiteError, match="needs at least one scenario"):
        save_suite(empty, tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


# ---- a loaded suite can't change


def test_a_loaded_suite_cannot_be_changed(tmp_path):
    suite = load_suite(saved(tmp_path))
    assert isinstance(suite.scenarios, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        suite.max_steps = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        suite.scenarios[0].width = 1
    with pytest.raises(AttributeError):
        suite.scenarios[0].own.append(UnitSpec("e1", 2, 2))


def test_a_list_of_scenarios_becomes_a_tuple():
    assert isinstance(SMALL.scenarios, tuple) and len(SMALL.scenarios) == 2


def test_editing_a_scenario_file_after_saving_is_caught(tmp_path):
    folder = saved(tmp_path)
    rewrite(folder / "scenarios" / "small_1.yaml", "fog: false", "fog: true")
    found = problems_loading(folder)
    assert len(found) == 1 and found[0].startswith("its battles or settings changed after it was saved")


@pytest.mark.parametrize(
    "old, new",
    [
        ("max_steps: 200", "max_steps: 300"),
        ("ticks_per_step: 10", "ticks_per_step: 5"),
        ("small_1\n- small_2", "small_2\n- small_1"),
    ],
    ids=["max_steps", "ticks_per_step", "the order"],
)
def test_editing_a_setting_or_the_order_after_saving_is_caught(tmp_path, old, new):
    folder = saved(tmp_path)
    rewrite(folder / "suite.yaml", old, new)
    assert any("changed after it was saved" in problem for problem in problems_loading(folder))


def test_the_name_and_description_can_change_without_changing_any_result(tmp_path):
    folder = saved(tmp_path)
    rewrite(
        folder / "suite.yaml",
        "name: small\ndescription: Two small battles.",
        "name: renamed\ndescription: Kept.",
    )
    assert load_suite(folder) == dataclasses.replace(SMALL, name="renamed", description="Kept.")


def test_windows_line_endings_dont_change_the_fingerprint(tmp_path):
    folder = saved(tmp_path)
    for path in [folder / "suite.yaml", *(folder / "scenarios").iterdir()]:
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert load_suite(folder) == SMALL


def test_the_fingerprint_is_the_same_on_every_machine():
    assert SMALL.fingerprint == Suite("x", list(SMALL.scenarios), 200, 10).fingerprint  # names don't count
    assert len(SMALL.fingerprint) == 16
    # fixed values: a change here means the shipped suites changed, and old results no longer pair with new ones
    assert {name: load_suite(name).fingerprint for name in SHIPPED} == {
        "presets": "c3ee6c84200d17ef",
        "generated_20": "b4197ec34807e42d",
        "eval_v1": "ecf057b17554e38d",
        "tune_v1": "5a248ce65778fe67",
        "val_v1": "f8c92cc9a0a011f2",
    }


def test_every_battle_and_setting_counts_towards_the_fingerprint():
    first = SMALL.scenarios[0]
    turned = dataclasses.replace(first.own[0], facing=((first.own[0].facing or 0) + 1) % 1024)
    moved = dataclasses.replace(first, own=[turned, *first.own[1:]])
    changes = [
        dataclasses.replace(SMALL, max_steps=201),
        dataclasses.replace(SMALL, ticks_per_step=11),
        dataclasses.replace(SMALL, scenarios=SMALL.scenarios[::-1]),
        dataclasses.replace(SMALL, scenarios=SMALL.scenarios[:1]),
        dataclasses.replace(SMALL, scenarios=[moved, SMALL.scenarios[1]]),
        dataclasses.replace(SMALL, scenarios=[dataclasses.replace(first, fog=True), SMALL.scenarios[1]]),
        dataclasses.replace(
            SMALL,
            scenarios=[
                dataclasses.replace(first, objectives=[Objective(ObjectiveKind.ATTACK, 5, 5)]),
                SMALL.scenarios[1],
            ],
        ),
    ]
    fingerprints = {suite.fingerprint for suite in changes}
    assert len(fingerprints) == len(changes) and SMALL.fingerprint not in fingerprints


# ---- what's wrong with a bad suite


def test_every_problem_with_a_suite_is_listed():
    bad = Suite(
        "bad name",
        [
            small_battle(1),
            small_battle(1),
            "not a scenario",
            Scenario("lonely", 20, 12, [UnitSpec("e1", 3, 5)]),
        ],
        max_steps=0,
        ticks_per_step=True,
        description=["not", "text"],
    )
    assert suite_problems(bad) == [
        "the suite's name 'bad name' cannot be used for a folder name",
        "the description must be text, not ['not', 'text']",
        "max_steps must be a whole number of at least 1, not 0",
        "ticks_per_step must be a whole number of at least 1, not True",
        "scenario 'small_1' is in the suite twice",
        "scenarios[2] must be a Scenario, not 'not a scenario'",
        "scenario 'lonely': each side needs at least one unit, and enemy has none",
    ]
    with pytest.raises(SuiteError, match=r"^suite 'bad name' is invalid:\n- ") as error:
        validate_suite(bad)
    assert len(error.value.problems) == 7 and isinstance(error.value, ValueError)


def test_scenario_names_that_differ_only_in_case_are_refused():
    upper = dataclasses.replace(small_battle(1), name="Small_1")
    found = suite_problems(Suite("case", [small_battle(1), upper], 200, 10))
    assert found == ["scenarios 'small_1' and 'Small_1' differ only in case, so they would share a file"]


def test_a_missing_suite_names_where_it_looked_and_what_exists(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_suite("no_such_suite")
    message = str(error.value)
    assert f"no suite in {SUITES_DIR / 'no_such_suite'}" in message and ", ".join(SHIPPED) in message
    with pytest.raises(FileNotFoundError, match="has no suite.yaml"):
        load_suite(tmp_path)


def test_broken_yaml_is_a_clear_error(tmp_path):
    (tmp_path / "suite.yaml").write_text("scenarios: [a, b\n", encoding="utf-8")
    with pytest.raises(SuiteError, match=r"^bad suite .*:\n- suite.yaml isn't valid YAML"):
        load_suite(tmp_path)


@pytest.mark.parametrize("text", ["", "- just\n- a list\n", "42\n"])
def test_an_index_that_isnt_a_mapping_is_a_clear_error(tmp_path, text):
    (tmp_path / "suite.yaml").write_text(text, encoding="utf-8")
    assert problems_loading(tmp_path) == [
        "suite.yaml must hold a mapping of keys such as max_steps and scenarios"
    ]


def test_every_problem_with_the_folder_is_listed(tmp_path):
    folder = saved(tmp_path)
    scenarios = folder / "scenarios"
    rewrite(folder / "suite.yaml", "name: small\n", "repeats: 3\nname: small\n")
    rewrite(
        folder / "suite.yaml",
        "- small_2\n",
        "- small_2\n- small_1\n- gone\n- bad name\n- broken\n- renamed\n",
    )
    rewrite(folder / "suite.yaml", "fingerprint: ", "fingerprint: 12345\nold_fingerprint: ")
    (scenarios / "broken.yaml").write_text("width: 20\n", encoding="utf-8")
    (scenarios / "renamed.yaml").write_bytes((scenarios / "small_1.yaml").read_bytes())
    (scenarios / "extra.yaml").write_bytes((scenarios / "small_1.yaml").read_bytes())
    (scenarios / "small_2.yml").write_bytes((scenarios / "small_2.yaml").read_bytes())
    assert problems_loading(folder) == [
        "unknown key 'repeats'",
        "unknown key 'old_fingerprint'",
        "the fingerprint must be text",
        "scenario 'small_1' is listed twice",
        "scenarios/gone.yaml is missing",
        "scenarios[4] 'bad name' is not a scenario name",
        "scenarios/broken.yaml: missing key 'height'",
        "scenarios/broken.yaml: missing key 'own'",
        "scenarios/broken.yaml: missing key 'enemy'",
        "scenarios/renamed.yaml holds scenario 'small_1'; a scenario's file must be named after it",
        "scenarios/extra.yaml is not listed in suite.yaml",
        "scenarios/small_2.yml is not listed in suite.yaml",
    ]


def test_missing_keys_are_listed(tmp_path):
    (tmp_path / "suite.yaml").write_text("name: bare\n", encoding="utf-8")
    assert problems_loading(tmp_path) == [
        "missing key 'max_steps'",
        "missing key 'ticks_per_step'",
        "missing key 'fingerprint'",
        "missing key 'scenarios'",
    ]


def test_bad_settings_are_listed_with_the_changed_fingerprint(tmp_path):
    folder = saved(tmp_path)
    rewrite(folder / "suite.yaml", "max_steps: 200", "max_steps: -1")
    found = problems_loading(folder)
    assert found[0] == "max_steps must be a whole number of at least 1, not -1"
    assert found[1].startswith("its battles or settings changed after it was saved") and len(found) == 2


def test_the_name_defaults_to_the_folders_name(tmp_path):
    folder = saved(tmp_path)
    rewrite(folder / "suite.yaml", "name: small\n", "")
    renamed = folder.rename(tmp_path / "from_folder")
    assert load_suite(renamed).name == "from_folder"


# ---- names and paths


def test_a_name_means_the_suites_folder_and_a_path_means_itself(tmp_path):
    assert suite_path("presets") == SUITES_DIR / "presets"
    assert suite_path(tmp_path / "anywhere") == tmp_path / "anywhere"


@pytest.mark.parametrize("name", ["../outside", "a/b", "with space", "", "con", "NUL"])
def test_a_name_that_cant_be_a_folder_is_refused(name):
    with pytest.raises(ValueError, match="is not the name of a suite"):
        load_suite(name)
    with pytest.raises(ValueError, match="is not the name of a suite"):
        save_suite(SMALL, name)


def test_saving_onto_a_file_is_refused(tmp_path):
    (tmp_path / "taken").write_text("a file", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        save_suite(SMALL, tmp_path / "taken", overwrite=True)


# ---- the project's suites


def test_the_projects_suites_load_and_are_valid():
    assert suite_names() == SHIPPED
    for name in SHIPPED:
        suite = load_suite(name)
        assert suite.name == name and suite_problems(suite) == []
        assert (suite.max_steps, suite.ticks_per_step) == (500, 10)


def test_the_projects_suites_hold_the_battles_they_describe():
    assert [scenario.name for scenario in load_suite("presets").scenarios] == list(PRESETS_SUITE)
    assert [scenario.name for scenario in load_suite("generated_20").scenarios] == [
        f"gen_{n}" for n in range(20)
    ]


@pytest.mark.parametrize("name", ["generated_20", "presets"])  # eval_v1 and val_v1: test_play_suite.py
def test_every_battle_in_a_loaded_suite_plays_to_an_end(name):
    suite = load_suite(name)
    for scenario in suite.scenarios:
        summary = run_episode(
            FakeGame(),
            scenario,
            AttackNearest(),
            CommandsCodec(),
            max_steps=suite.max_steps,
        )
        assert summary.scenario == scenario.name
        assert summary.outcome in ("win", "lose", "truncated") and 0 < summary.steps <= suite.max_steps
