"""C21: the lerobot-train options `oa train` builds, its log summary, and the held-out check's arithmetic."""

import json

import pytest

from openra_agent import cli
from openra_agent.policies.check import CheckResult
from openra_agent.policies.export import EXPORT
from openra_agent.policies.train import RENAME, TrainSettings, checkpoints, log_summary, train_options
from openra_agent.squads.action import SquadAction, SquadVerb

SETTINGS = TrainSettings(
    steps=3000, batch_size=16, save_every=1000, num_workers=2, device="cuda", precision="bf16"
)


def exported(root, name="train_v1"):
    root.mkdir(parents=True)
    (root / EXPORT).write_text(json.dumps({"name": name}), encoding="utf-8")
    return root


def test_the_options_are_c1s_with_the_datasets_and_settings(tmp_path):
    root = exported(tmp_path / "datasets" / "train_v1")
    options = train_options(root, "C:/models/smolvla", tmp_path / "out", SETTINGS)
    assert "--dataset.repo_id=local/train_v1" in options and f"--dataset.root={root}" in options
    assert "--policy.path=C:/models/smolvla" in options  # a folder, never the Hub id (the Windows path bug)
    assert "--policy.n_action_steps=1" in options and "--policy.push_to_hub=false" in options
    assert f"--rename_map={json.dumps(RENAME)}" in options
    assert "--accelerator.mixed_precision=bf16" in options
    assert {"--steps=3000", "--batch_size=16", "--save_freq=1000", "--num_workers=2", "--seed=0"} <= set(
        options
    )
    fp32 = train_options(root, "m", tmp_path / "out", TrainSettings(10, 4, 10, 0, "cpu", "fp32"))
    assert "--accelerator.mixed_precision=no" in fp32 and "--policy.device=cpu" in fp32


def test_bad_settings_are_listed():
    bad = TrainSettings(steps=0, batch_size=4, save_every=1, num_workers=-1, device="cuda", precision="fp8")
    assert bad.problems() == [
        "steps must be at least 1, not 0",
        "num_workers must be at least 0, not -1",
        "precision must be one of bf16, fp16, fp32, not 'fp8'",
    ]


def test_the_log_summary_reads_lerobots_progress_lines():
    log = (
        "INFO step:50 smpl:800 ep:3 epch:0.01 loss:1.234 grdn:5.0 lr:1e-04 updt_s:0.612 data_s:0.010 mem_gb:4.1\n"
        "INFO step:100 smpl:1K ep:6 epch:0.02 loss:0.876 grdn:4.0 lr:1e-04 updt_s:0.503 data_s:0.009 mem_gb:4.3\n"
    )
    assert log_summary(log) == {
        "seconds_per_step": 0.503,
        "loss_first_last": [1.234, 0.876],
        "losses": [1.234, 0.876],
        "peak_gpu_gb": 4.3,
    }
    assert log_summary("nothing logged")["seconds_per_step"] is None


def test_checkpoints_are_listed_in_step_order(tmp_path):
    for step in ("010000", "005000", "last"):
        (tmp_path / "lerobot" / "checkpoints" / step / "pretrained_model").mkdir(parents=True)
    assert [path.parent.name for path in checkpoints(tmp_path)] == ["005000", "010000"]
    assert checkpoints(tmp_path / "nothing") == []


def test_oa_train_and_vla_check_need_an_exported_dataset(tmp_path, capsys):
    data = f"paths.data={tmp_path.as_posix()}"
    assert cli.main(["train", "--dataset", "missing", "--set", data]) == 1
    assert "make one with `oa export`" in capsys.readouterr().err
    exported(tmp_path / "datasets" / "small")
    assert cli.main(["train", "--dataset", "small", "--precision", "fp8", "--set", data]) == 1
    assert "precision must be one of" in capsys.readouterr().err
    assert (
        cli.main(["vla-check", "--checkpoint", str(tmp_path / "none"), "--dataset", "small", "--set", data])
        == 1
    )
    assert "no checkpoint at" in capsys.readouterr().err


def test_the_check_counts_matches_against_always_guessing_the_commonest():
    result = CheckResult()
    attack = SquadAction(SquadVerb.ATTACK, target=1)
    move = SquadAction(SquadVerb.ATTACK_MOVE, x=0.5, y=0.5)
    result.add(attack, attack)  # right
    result.add(SquadAction(SquadVerb.ATTACK, target=2), attack)  # right verb, wrong target
    result.add(SquadAction(SquadVerb.ATTACK_MOVE, x=0.55, y=0.45), move)  # near
    result.add(SquadAction(SquadVerb.ATTACK, target=1), move)  # wrong verb, far: |dx| + |dy| = 0
    summary = result.to_dict()
    assert summary["verb_accuracy"] == 0.75 and summary["verb_baseline"] == 0.5
    assert summary["target_accuracy"] == 0.5 and summary["target_baseline"] == 1.0
    assert summary["moves_near"] == 1.0 and summary["move_distance"] == pytest.approx(0.05)
    assert "verb matches the label: 75%" in result.text()
