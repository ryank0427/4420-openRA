"""C22: each checkpoint plays the validation suite; the one with the most wins, then fewest losses, is chosen."""

import json

import pytest
from fake_game import FakeGame

from openra_agent import cli
from openra_agent.agents import make_agent
from openra_agent.battle import parallel
from openra_agent.battle.examples import small_battle
from openra_agent.eval import run
from openra_agent.eval.suite import Suite, save_suite
from openra_agent.policies.agent import VLAAgent
from openra_agent.policies.choose import CHOSEN, CheckpointResult, best, step_of, table
from openra_agent.squads.action import SquadAction, SquadVerb, encode
from openra_agent.squads.manager import SquadManager


def result(step, win, draw, lose):
    return CheckpointResult(f"c/{step}", f"vla-x-{step}", step, win, draw, lose, 0, f"runs/{step}")


def test_the_most_wins_then_fewest_losses_then_the_earliest_step_is_chosen():
    assert best([result(5000, 20, 5, 15), result(10000, 22, 0, 18), result(15000, 22, 4, 14)]).step == 15000
    assert best([result(5000, 20, 0, 20), result(10000, 20, 0, 20)]).step == 5000
    with pytest.raises(ValueError, match="no checkpoints"):
        best([])


def test_the_table_marks_the_choice_in_step_order():
    results = [result(10000, 22, 0, 18), result(5000, 20, 5, 15)]
    lines = table(results, results[0]).splitlines()
    assert lines[1].split()[0] == "5000" and lines[2].endswith("<- chosen")


def test_step_of_reads_the_checkpoint_folder(tmp_path):
    assert step_of(tmp_path / "checkpoints" / "025000" / "pretrained_model") == 25000
    assert step_of(tmp_path / "mine") == 0


class Always:
    def __init__(self, action):
        self.vector = encode(action)

    def decide(self, inputs):
        return self.vector


def stand_in_agent(name, seed=0, noise=0.0):
    """the 10,000-step checkpoint plays as the teacher, the others stand still: so 10,000 wins the choice"""
    if "010000" in name:
        return make_agent("teacher", seed)
    return SquadManager(VLAAgent(Always(SquadAction(SquadVerb.STOP))), skip_repeats=True)


def test_oa_choose_plays_every_checkpoint_and_saves_the_choice(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(parallel, "live_client", lambda url, ticks: FakeGame(ticks))
    monkeypatch.setattr(run, "make_agent", stand_in_agent)
    train_run = tmp_path / "train" / "20261130-000000_full"
    for step in ("005000", "010000"):
        folder = train_run / "lerobot" / "checkpoints" / step / "pretrained_model"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")
    suite = Suite("tiny", [small_battle(1), small_battle(2)], 60, 10)
    save_suite(suite, tmp_path / "suites" / "tiny")
    options = ["--run", str(train_run), "--suite", str(tmp_path / "suites" / "tiny"), "--url", "fake"]
    assert (
        cli.main(["choose", *options, "--check-frames", "0", "--set", f"paths.data={tmp_path.as_posix()}"])
        == 0
    )
    chosen = json.loads((train_run / CHOSEN).read_text(encoding="utf-8"))
    assert chosen["chosen"]["step"] == 10000 and chosen["chosen"]["label"] == "vla-full-10000"
    assert [r["step"] for r in chosen["results"]] == [5000, 10000]
    assert all(r["win"] + r["draw"] + r["lose"] == 4 for r in chosen["results"])
    assert chosen["suite"] == {"name": "tiny", "fingerprint": suite.fingerprint, "repeats": 2}
    assert len(list((tmp_path / "runs").glob("*_eval_tiny_vla-full-*"))) == 2  # each saved as an oa eval run
    assert "<- chosen" in capsys.readouterr().out


def test_oa_choose_needs_a_training_run_with_checkpoints(tmp_path, capsys):
    assert cli.main(["choose", "--run", str(tmp_path), "--url", "fake"]) == 1
    assert "no checkpoints in" in capsys.readouterr().err


def test_oa_choose_steps_plays_only_the_checkpoints_named(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(parallel, "live_client", lambda url, ticks: FakeGame(ticks))
    monkeypatch.setattr(run, "make_agent", stand_in_agent)
    train_run = tmp_path / "train" / "20261130-000000_full"
    for step in ("005000", "010000", "015000"):
        folder = train_run / "lerobot" / "checkpoints" / step / "pretrained_model"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")
    save_suite(Suite("tiny", [small_battle(1)], 60, 10), tmp_path / "suites" / "tiny")
    options = ["--run", str(train_run), "--suite", str(tmp_path / "suites" / "tiny"), "--url", "fake"]
    common = ["--check-frames", "0", "--repeats", "1", "--set", f"paths.data={tmp_path.as_posix()}"]
    assert cli.main(["choose", *options, *common, "--steps", "10000,15000"]) == 0
    chosen = json.loads((train_run / CHOSEN).read_text(encoding="utf-8"))
    assert [r["step"] for r in chosen["results"]] == [10000, 15000]
    assert cli.main(["choose", *options, *common, "--steps", "20000"]) == 1
    assert "no checkpoint at step [20000]" in capsys.readouterr().err
    assert cli.main(["choose", *options, *common, "--steps", "ten"]) == 1
    assert "--steps must be training steps" in capsys.readouterr().err
