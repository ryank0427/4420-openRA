"""Steps C19 and C20: `oa record` records an agent on the training mix; `oa stats` summarizes and checks the runs."""

import pytest
from fake_game import FakeGame

from openra_agent import cli
from openra_agent.agents import make_agent
from openra_agent.agents.teacher import LabelPlayer, Teacher
from openra_agent.battle import parallel
from openra_agent.eval.mixes import TRAINING_SEEDS
from openra_agent.record.recorder import BATTLES, check_run, formats, read_run
from openra_agent.record.stats import battle_stats
from openra_agent.squads.action import SquadVerb
from openra_agent.squads.manager import SquadManager


@pytest.fixture
def fake_server(monkeypatch):
    monkeypatch.setattr(parallel, "live_client", lambda url, ticks: FakeGame(ticks))


def oa_record(tmp_path, *extra: str) -> int:
    return cli.main(["record", "--url", "fake", "--set", f"paths.data={tmp_path / 'data'}", *extra])


def runs(tmp_path) -> list:
    return sorted((tmp_path / "data" / "runs").iterdir())


def test_record_plays_the_training_mix_and_records_every_battle(tmp_path, fake_server, capsys):
    assert oa_record(tmp_path, "--agent", "teacher", "--each", "1") == 0
    (folder,) = runs(tmp_path)
    assert folder.name.endswith("_record_teacher")
    recording = read_run(folder)
    assert recording.meta["formats"] == formats()
    episodes = list(recording.episodes())
    names = [episode.scenario.name for episode in episodes]
    assert len(episodes) == 4 and all(int(name[4:]) >= TRAINING_SEEDS for name in names)
    assert {episode.agent for episode in episodes} == {"teacher"}
    assert len({episode.seed for episode in episodes}) == 4  # each battle its own game seed
    assert check_run(folder) == []
    out = capsys.readouterr().out
    assert "teacher records 4 battles (seeds 1000000-" in out and "[4/4]" in out
    assert "battles: 4 recorded, 0 failed" in out and "check: every stored action decodes" in out


def test_the_teachers_labels_hold_its_standing_orders(tmp_path, fake_server):
    assert oa_record(tmp_path, "--agent", "teacher", "--each", "1") == 0
    stats = battle_stats(runs(tmp_path))
    assert stats.label_verbs[SquadVerb.NO_OP.name] < stats.action_verbs[SquadVerb.NO_OP.name]
    assert stats.held > 0 and stats.noisy == 0  # NO_OP played, the order labelled; no noise asked for


def test_noise_is_counted_apart_from_held_orders(tmp_path, fake_server):
    assert oa_record(tmp_path, "--agent", "teacher", "--each", "1", "--noise", "0.5") == 0
    stats = battle_stats(runs(tmp_path))
    assert stats.noisy > 0 and stats.held > 0 and stats.held + stats.noisy < stats.squad_steps


def test_noise_and_a_name_and_another_first_seed(tmp_path, fake_server, capsys):
    assert (
        oa_record(tmp_path, "--agent", "teacher", "--each", "1", "--noise", "0.2", "--first-seed", "1100000")
        == 0
    )
    (folder,) = runs(tmp_path)
    assert folder.name.endswith("_record_teacher_noise0.2")
    episodes = list(read_run(folder).episodes())
    assert all(int(e.scenario.name[4:]) >= 1_100_000 for e in episodes)
    assert {e.agent for e in episodes} == {"teacher(noise=0.2)"}
    assert oa_record(tmp_path, "--agent", "teacher", "--each", "1", "--name", "mine") == 0
    assert sum(run.name.endswith("_record_mine") for run in runs(tmp_path)) == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            ["--agent", "teacher", "--each", "1", "--first-seed", "300000"],
            "--first-seed must be at least 1000000",
        ),
        (["--agent", "teacher", "--each", "0"], "--each must be at least 1"),
        (["--agent", "attack-nearest", "--each", "1", "--noise", "0.2"], "only teacher can play with noise"),
        (["--agent", "attack-nearest", "--each", "1"], "only a SquadManager's squad actions can be recorded"),
    ],
)
def test_bad_options_are_refused(tmp_path, fake_server, capsys, options, message):
    assert oa_record(tmp_path, *options) == 1
    assert message in capsys.readouterr().err


def test_stats_summarizes_several_runs_and_check_catches_a_broken_one(tmp_path, fake_server, capsys):
    oa_record(tmp_path, "--agent", "teacher", "--each", "1")
    oa_record(tmp_path, "--agent", "teacher", "--each", "1", "--first-seed", "1100000")
    capsys.readouterr()
    folders = runs(tmp_path)
    assert cli.main(["stats", *map(str, folders)]) == 0
    out = capsys.readouterr().out
    assert "battles: 8 recorded, 0 failed" in out and "fog = fog: 4 battles" in out and "enemy = hold" in out
    lines = (folders[0] / BATTLES).read_text(encoding="utf-8").splitlines()
    (folders[0] / BATTLES).write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")  # one battle unlisted
    assert cli.main(["stats", str(folders[0])]) == 1
    assert "isn't listed in battles.jsonl" in capsys.readouterr().out


def test_stats_on_a_folder_that_isnt_a_recording_is_a_clear_error(tmp_path, capsys):
    assert cli.main(["stats", str(tmp_path)]) == 1
    assert "isn't a recorded run" in capsys.readouterr().err


def test_stats_warns_about_a_no_op_heavy_or_lopsided_or_failed_dataset(tmp_path, fake_server):
    oa_record(tmp_path, "--agent", "teacher", "--each", "1")
    stats = battle_stats(runs(tmp_path))
    stats.label_verbs[SquadVerb.NO_OP.name] = stats.squad_steps
    stats.combinations["fog/hold"] = 0
    stats.failed = 2
    warnings = stats.warnings()
    assert "2 battles failed and weren't recorded" in warnings
    assert any(w.startswith("100% of labels are NO_OP") for w in warnings)
    assert "fog/hold has only 0% of the battles" in warnings


def test_make_agent_gives_the_noisy_teacher_and_the_label_player():
    noisy = make_agent("teacher", 3, 0.2)
    assert isinstance(noisy.agent, Teacher) and noisy.agent.noise == 0.2 and noisy.agent.seed == 3
    labels = make_agent("teacher-labels", 3)
    assert isinstance(labels, SquadManager) and labels.skip_repeats
    assert isinstance(labels.agent, LabelPlayer) and isinstance(labels.agent.agent, Teacher)
    assert labels.agent.agent.noise == 0  # never noisy: it plays the clean labels
