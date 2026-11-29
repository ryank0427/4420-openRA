"""C21: recorded runs become a LeRobot dataset, one frame per squad-step. Needs the vla extra, so CI skips it."""

import functools
import json

import pytest
from fake_game import FakeGame

from openra_agent import cli
from openra_agent.agents import make_agent
from openra_agent.battle.parallel import BattleJob
from openra_agent.core.config import load_config
from openra_agent.core.types import StepSettings
from openra_agent.eval.mixes import TRAINING_SEEDS, mix
from openra_agent.record.recorder import new_recording, read_run, record_many
from openra_agent.render.inputs import input_formats, squad_inputs

lerobot = pytest.importorskip("lerobot")
np = pytest.importorskip("numpy")

from openra_agent.policies.export import (
    ACTION,
    MAP_IMAGE,
    STATE,
    TACTICAL_IMAGE,
    export,
    read_export,
)


def fake_client(url, ticks):
    return FakeGame(ticks)


def recorded(tmp_path, battles=2):
    folder = new_recording(
        load_config(overrides=[f"paths.data={tmp_path.as_posix()}"], local=False), "export"
    )
    record_many(
        folder,
        [BattleJob(s, seed=n) for n, s in enumerate(mix(1, TRAINING_SEEDS)[:battles])],
        functools.partial(make_agent, "teacher", 0),
        agent="teacher",
        urls=["fake"],
        settings=StepSettings(25, 10),
        make_client=fake_client,
        processes=False,
    )
    return folder


def test_every_squad_step_becomes_a_frame_with_its_inputs_and_label(tmp_path):
    from lerobot.datasets import LeRobotDataset

    run = recorded(tmp_path)
    notes = export([run], tmp_path / "dataset", "test")
    episodes = list(read_run(run).episodes())
    squads = [squad for episode in episodes for step in episode.steps for squad in step.squads]
    assert notes["battles"] == 2 and notes["episodes"] == 2 and notes["frames"] == len(squads)
    assert notes["formats"] == input_formats() and notes["tasks"] == [
        "Attack the enemy at the objective marker."
    ]
    assert read_export(tmp_path / "dataset") == notes

    dataset = LeRobotDataset("local/test", root=tmp_path / "dataset")
    assert len(dataset) == len(squads)
    item, first = dataset[0], squads[0]
    inputs = squad_inputs(first.view)
    assert np.allclose(item[ACTION].numpy(), first.label_vector)
    assert np.allclose(item[STATE].numpy(), inputs.state)
    assert item["task"] == inputs.instruction
    assert tuple(item[MAP_IMAGE].shape) == tuple(item[TACTICAL_IMAGE].shape) == (3, 256, 256)
    expected = np.asarray(inputs.map_image, dtype=np.float32).transpose(2, 0, 1) / 255
    assert np.allclose(item[MAP_IMAGE].numpy(), expected, atol=1 / 255)  # PNG is lossless
    last = dataset[len(dataset) - 1]
    assert np.allclose(last[ACTION].numpy(), squads[-1].label_vector)


def test_an_existing_dataset_is_never_overwritten(tmp_path):
    run = recorded(tmp_path, battles=1)
    (tmp_path / "dataset").mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        export([run], tmp_path / "dataset", "test")


def test_oa_export_writes_to_data_datasets(tmp_path, capsys):
    run = recorded(tmp_path, battles=1)
    assert (
        cli.main(["export", str(run), "--name", "small", "--set", f"paths.data={tmp_path.as_posix()}"]) == 0
    )
    notes = json.loads((tmp_path / "datasets" / "small" / "export.json").read_text(encoding="utf-8"))
    assert notes["battles"] == 1 and "1 battles, 1 episodes" in capsys.readouterr().out
    assert (
        cli.main(["export", str(run), "--name", "small", "--set", f"paths.data={tmp_path.as_posix()}"]) == 1
    )


def test_a_parallel_export_gives_the_same_frames_in_the_same_order(tmp_path):
    from lerobot.datasets import LeRobotDataset

    run = recorded(tmp_path, battles=3)
    single = export([run], tmp_path / "single", "single")
    parallel = export([run], tmp_path / "parallel", "parallel", workers=2)
    assert {k: parallel[k] for k in ("battles", "episodes", "frames", "tasks")} == {
        k: single[k] for k in ("battles", "episodes", "frames", "tasks")
    }
    assert not (tmp_path / "parallel.shards").exists()  # the shards are removed after merging
    one, two = (
        LeRobotDataset("local/single", root=tmp_path / "single"),
        LeRobotDataset("local/parallel", root=tmp_path / "parallel"),
    )
    assert (
        len(one) == len(two) == single["frames"] and one.meta.total_episodes == two.meta.total_episodes == 3
    )
    for index in range(len(one)):
        first, second = one[index], two[index]
        for key in (ACTION, STATE, MAP_IMAGE, TACTICAL_IMAGE):
            assert np.array_equal(first[key].numpy(), second[key].numpy()), (index, key)
        assert first["episode_index"] == second["episode_index"]
