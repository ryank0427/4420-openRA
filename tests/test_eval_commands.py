"""Step 5.3: `oa eval` plays a suite and saves its results in a run folder; `oa compare` compares two of them."""

import json

import pytest
from fake_game import FakeGame

from openra_agent import cli
from openra_agent.battle import parallel
from openra_agent.battle.examples import small_battle
from openra_agent.battle.scenario import EnemyControl
from openra_agent.eval.run import RESULTS, read_results
from openra_agent.eval.suite import Suite, save_suite

SMALL = Suite("small", [small_battle(1), small_battle(2, fog=True, enemy_control=EnemyControl.HOLD)], 100, 10)


@pytest.fixture
def fake_server(monkeypatch):
    monkeypatch.setattr(parallel, "live_client", lambda url, ticks: FakeGame(ticks))


def oa_eval(tmp_path, agent: str, *extra: str, suite: Suite = SMALL) -> int:
    folder = tmp_path / "suites" / suite.name
    if not folder.exists():
        save_suite(suite, folder)
    options = [
        "--agent",
        agent,
        "--suite",
        str(folder),
        "--url",
        "fake",
        "--set",
        f"paths.data={tmp_path / 'data'}",
    ]
    return cli.main(["eval", *options, *extra])


def runs(tmp_path) -> list:
    return sorted((tmp_path / "data" / "runs").iterdir())


def test_eval_saves_every_result_and_its_provenance_in_a_run_folder(tmp_path, fake_server, capsys):
    assert oa_eval(tmp_path, "teacher", "--repeats", "2") == 0
    (folder,) = runs(tmp_path)
    assert folder.name.endswith("_eval_small_teacher")
    results = read_results(folder)
    assert len(results) == 4 and {r.agent for r in results} == {"teacher"}
    assert all(r.summary is not None and r.fingerprint == SMALL.fingerprint for r in results)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["formats"] == {"objective": 1} and "git" in meta
    out = capsys.readouterr().out
    assert "teacher plays small" in out and "[4/4]" in out and "teacher: 4 battles" in out


def test_a_label_names_the_agent_in_its_results(tmp_path, fake_server):
    assert oa_eval(tmp_path, "teacher", "--repeats", "1", "--label", "teacher-v2") == 0
    assert {r.agent for r in read_results(runs(tmp_path)[0])} == {"teacher-v2"}


def test_compare_reads_two_run_folders(tmp_path, fake_server, capsys):
    assert oa_eval(tmp_path, "attack-nearest", "--repeats", "1") == 0
    assert oa_eval(tmp_path, "teacher", "--repeats", "1") == 0
    first, second = runs(tmp_path)
    capsys.readouterr()
    assert cli.main(["compare", str(first), str(second / RESULTS)]) == 0
    out = capsys.readouterr().out
    assert "(baseline) vs" in out and "paired (2)" in out and "== fog = fog" in out


def test_compare_refuses_results_from_different_suites(tmp_path, fake_server, capsys):
    assert oa_eval(tmp_path, "teacher", "--repeats", "1") == 0
    assert (
        oa_eval(tmp_path, "teacher", "--repeats", "1", suite=Suite("other", [small_battle(3)], 100, 10)) == 0
    )
    first, second = sorted(runs(tmp_path), key=lambda p: "other" in p.name)
    assert cli.main(["compare", str(first), str(second)]) == 1
    assert "different suites or settings" in capsys.readouterr().err


def test_a_missing_suite_or_results_is_a_clear_error(tmp_path, capsys):
    assert cli.main(["eval", "--agent", "teacher", "--suite", "no_such_suite", "--url", "fake"]) == 1
    assert "no suite in" in capsys.readouterr().err
    assert cli.main(["compare", str(tmp_path), str(tmp_path)]) == 1
    assert f"no results in {tmp_path}" in capsys.readouterr().err
