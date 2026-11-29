"""
turns recorded runs into a LeRobot dataset for training SmolVLA
"""

import json
import multiprocessing
import shutil
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from openra_agent.record.recorder import Episode, read_episode, read_run
from openra_agent.render.inputs import input_formats, squad_inputs
from openra_agent.render.state_vector import STATE_SIZE
from openra_agent.render.views import IMAGE_SIZE
from openra_agent.squads.action import ACTION_SIZE

FPS = 5
MAP_IMAGE = "observation.images.map"
TACTICAL_IMAGE = "observation.images.tactical"
STATE = "observation.state"
ACTION = "action"
EXPORT = "export.json"
IMAGE_WRITER_THREADS = 4
SHARDS = ".shards"


def features() -> dict:
    image = {"dtype": "image", "shape": (IMAGE_SIZE, IMAGE_SIZE, 3), "names": ["height", "width", "channels"]}
    return {
        MAP_IMAGE: image,
        TACTICAL_IMAGE: image,
        STATE: {"dtype": "float32", "shape": (STATE_SIZE,), "names": None},
        ACTION: {"dtype": "float32", "shape": (ACTION_SIZE,), "names": None},
    }


def export(
    runs: Sequence[Path],
    root: Path,
    name: str,
    on_battle: Callable[[int], None] | None = None,
    workers: int = 1,
) -> dict:
    """
    writes the dataset to root, which mustn't exist yet; returns what's written to its export.json
    on_battle gets the number of battles done: after each battle, or after each shard with workers > 1
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, not {workers}")
    if root.exists():
        raise FileExistsError(f"{root} already exists: choose another name, or delete it first")
    recordings = [
        read_run(run) for run in runs
    ]  # refuses a run from another format before anything is written
    battles = [path for recording in recordings for path in recording.episode_folders()]
    shards = _split(battles, workers)
    if len(shards) == 1:
        counts = _export_shard(shards[0], root, name, on_battle)
    else:
        counts = _export_in_parallel(shards, root, name, on_battle)
    notes = {
        "name": name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "formats": input_formats(),
        "runs": [str(run) for run in runs],
        "run_formats": [recording.meta.get("formats", {}) for recording in recordings],
        **counts,
    }
    (root / EXPORT).write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return notes


def _split(battles: list[Path], workers: int) -> list[list[Path]]:
    """consecutive shards of nearly equal size, so the merged dataset keeps the runs' order"""
    count = min(workers, len(battles)) or 1
    size, extra = divmod(len(battles), count)
    shards, start = [], 0
    for index in range(count):
        end = start + size + (index < extra)
        shards.append(battles[start:end])
        start = end
    return shards


def _export_shard(
    battles: Sequence[Path], root: Path, name: str, on_battle: Callable[[int], None] | None = None
) -> dict:
    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset.create(
        repo_id=f"local/{name}",
        fps=FPS,
        features=features(),
        root=root,
        use_videos=False,
        image_writer_threads=IMAGE_WRITER_THREADS,
    )
    done = episodes = frames = 0
    tasks: set[str] = set()
    for folder in battles:
        for squad_frames in _squad_frames(read_episode(folder)):
            for frame in squad_frames:
                tasks.add(frame["task"])
                dataset.add_frame(frame)
                frames += 1
            dataset.save_episode()
            episodes += 1
        done += 1
        if on_battle is not None:
            on_battle(done)
    dataset.finalize()
    return {"battles": done, "episodes": episodes, "frames": frames, "tasks": sorted(tasks)}


def _shard_job(job: tuple[list[Path], Path, str]) -> dict:
    return _export_shard(*job)


def _export_in_parallel(
    shards: list[list[Path]], root: Path, name: str, on_battle: Callable[[int], None] | None
) -> dict:
    from lerobot.datasets.aggregate import aggregate_datasets

    staging = root.with_name(root.name + SHARDS)
    shutil.rmtree(staging, ignore_errors=True)  # left by an export that was stopped
    jobs = [(shard, staging / f"{index:03d}", f"{name}_{index:03d}") for index, shard in enumerate(shards)]
    done = 0
    results = []
    with multiprocessing.get_context("spawn").Pool(len(jobs)) as pool:
        for result in pool.imap(_shard_job, jobs):  # in shard order
            results.append(result)
            done += result["battles"]
            if on_battle is not None:
                on_battle(done)
    aggregate_datasets(
        repo_ids=[f"local/{shard_name}" for _, _, shard_name in jobs],
        aggr_repo_id=f"local/{name}",
        roots=[shard_root for _, shard_root, _ in jobs],
        aggr_root=root,
    )
    shutil.rmtree(staging)
    return {
        "battles": sum(r["battles"] for r in results),
        "episodes": sum(r["episodes"] for r in results),
        "frames": sum(r["frames"] for r in results),
        "tasks": sorted({task for r in results for task in r["tasks"]}),
    }


def _squad_frames(episode: Episode) -> list[list[dict]]:
    """each squad's frames in step order; a battle with no steps gives none"""
    import numpy as np

    by_squad: dict[int, list[dict]] = {}
    for step in episode.steps:
        for squad in step.squads:
            if squad.label_vector is None:
                raise ValueError(
                    f"battle {episode.index}, step {step.step}, squad {squad.squad}: its label isn't a SquadAction, "
                    "so there's no action vector to train on"
                )
            inputs = squad_inputs(squad.view)
            by_squad.setdefault(squad.squad, []).append(
                {
                    MAP_IMAGE: np.asarray(inputs.map_image, dtype=np.uint8),
                    TACTICAL_IMAGE: np.asarray(inputs.tactical_image, dtype=np.uint8),
                    STATE: np.asarray(inputs.state, dtype=np.float32),
                    ACTION: np.asarray(squad.label_vector, dtype=np.float32),
                    "task": inputs.instruction,
                }
            )
    return [by_squad[squad] for squad in sorted(by_squad)]


def read_export(root: Path) -> dict:
    path = root / EXPORT
    if not path.is_file():
        raise FileNotFoundError(f"{root} isn't an exported dataset: it has no {EXPORT}")
    return json.loads(path.read_text(encoding="utf-8"))
