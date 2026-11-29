from pathlib import Path

import pytest

from openra_agent.core.config import CONFIG_DIR, REPO_ROOT, ConfigError, load_config, parse_override
from openra_agent.core.types import StepSettings, step_problems

DEFAULT = """
machine:
  name: null
paths:
  data: data
server:
  image: null
  sessions: 2
"""


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "configs"
    directory.mkdir()
    (directory / "default.yaml").write_text(DEFAULT, encoding="utf-8")
    return directory


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_only(config_dir):
    config = load_config(config_dir=config_dir)
    assert config.get("server.sessions") == 2
    assert config.get("machine.name") is None
    assert config.sources == [str(config_dir / "default.yaml")]


def test_layers_apply_in_order(config_dir, tmp_path):
    write(config_dir / "local.yaml", "machine: {name: desktop}\nserver: {sessions: 4}\n")
    first = write(tmp_path / "first.yaml", "server: {sessions: 8}\n")
    second = write(tmp_path / "second.yaml", "server: {sessions: 16, image: img@sha256:abc}\n")
    config = load_config([first, second], ["server.sessions=32"], config_dir=config_dir)

    assert config.get("machine.name") == "desktop"  # local.yaml, untouched later
    assert config.get("server.image") == "img@sha256:abc"  # second --config file
    assert config.get("server.sessions") == 32  # --set wins
    assert config.sources == [
        str(config_dir / "default.yaml"),
        str(config_dir / "local.yaml"),
        str(first),
        str(second),
        "--set server.sessions=32",
    ]


def test_local_yaml_is_optional(config_dir):
    assert not (config_dir / "local.yaml").exists()
    assert load_config(config_dir=config_dir).get("paths.data") == "data"


def test_local_false_leaves_this_machines_settings_out(config_dir):
    write(config_dir / "local.yaml", "server: {sessions: 4}\n")
    config = load_config(config_dir=config_dir, local=False)
    assert config.get("server.sessions") == 2 and config.sources == [str(config_dir / "default.yaml")]


def test_step_settings_come_from_the_runner_section():
    assert StepSettings.from_config(load_config(local=False)) == StepSettings(500, 10)
    changed = load_config(overrides=["runner.max_steps=50", "runner.ticks_per_step=5"])
    assert StepSettings.from_config(changed) == StepSettings(max_steps=50, ticks_per_step=5)


def test_bad_step_settings_list_every_problem():
    with pytest.raises(ValueError) as error:
        StepSettings(0, True)
    assert str(error.value) == (
        "bad step settings:\n"
        "- max_steps must be a whole number of at least 1, not 0\n"
        "- ticks_per_step must be a whole number of at least 1, not True"
    )
    assert step_problems(500, 10) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a.b=4", ("a.b", 4)),
        ("a=1.5", ("a", 1.5)),
        ("a=true", ("a", True)),
        ("a=null", ("a", None)),
        ("a=", ("a", None)),
        ("a=x=y", ("a", "x=y")),
        ("a=[1, 2]", ("a", [1, 2])),
        ("a=img@sha256:abc", ("a", "img@sha256:abc")),
    ],
)
def test_parse_override(text, expected):
    assert parse_override(text) == expected


@pytest.mark.parametrize("text", ["novalue", "=4", "a=[1, 2"])
def test_bad_override(text):
    with pytest.raises(ConfigError):
        parse_override(text)


def test_unknown_key_is_an_error(config_dir, tmp_path):
    with pytest.raises(ConfigError, match="unknown key 'server.sesions'"):
        load_config(overrides=["server.sesions=4"], config_dir=config_dir)
    typo = write(tmp_path / "typo.yaml", "machnie: {name: x}\n")
    with pytest.raises(ConfigError, match="unknown key 'machnie'"):
        load_config([typo], config_dir=config_dir)


def test_section_and_value_cannot_swap(config_dir):
    with pytest.raises(ConfigError, match="is a section"):
        load_config(overrides=["server=4"], config_dir=config_dir)
    with pytest.raises(ConfigError, match="single value"):
        load_config(overrides=["paths.data={a: 1}"], config_dir=config_dir)


def test_missing_and_invalid_files(config_dir, tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config([tmp_path / "missing.yaml"], config_dir=config_dir)
    with pytest.raises(ConfigError, match="mapping"):
        load_config([write(tmp_path / "list.yaml", "- a\n- b\n")], config_dir=config_dir)
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config([write(tmp_path / "bad.yaml", "a: [1\n")], config_dir=config_dir)


def test_empty_layer_changes_nothing(config_dir, tmp_path):
    assert (
        load_config([write(tmp_path / "empty.yaml", "")], config_dir=config_dir).get("server.sessions") == 2
    )


def test_path_expansion(config_dir, monkeypatch, tmp_path):
    monkeypatch.setenv("OA_TEST_ROOT", str(tmp_path))
    relative = load_config(config_dir=config_dir)
    assert relative.path("paths.data") == REPO_ROOT / "data"
    absolute = load_config(overrides=["paths.data=$OA_TEST_ROOT/data"], config_dir=config_dir)
    assert absolute.path("paths.data") == tmp_path / "data"


def test_repository_configs_are_valid():
    """The real default.yaml loads, and every example machine file applies cleanly on top of it."""
    load_config(config_dir=CONFIG_DIR)
    machine_files = sorted((CONFIG_DIR / "machines").glob("*.yaml"))
    assert machine_files
    for machine_file in machine_files:
        assert load_config([machine_file]).get("machine.name") == machine_file.stem
