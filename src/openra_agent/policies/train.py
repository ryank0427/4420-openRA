"""
fine-tunes SmolVLA on an exported dataset with LeRobot's lerobot-train
"""

import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from openra_agent.policies.export import MAP_IMAGE, TACTICAL_IMAGE, read_export

BASE_MODEL = "lerobot/smolvla_base"
RENAME = {MAP_IMAGE: "observation.images.camera1", TACTICAL_IMAGE: "observation.images.camera2"}
MIXED_PRECISION = {"bf16": "bf16", "fp16": "fp16", "fp32": "no"}
OUTPUT = "lerobot"
LOG = "train.log"


@dataclass(frozen=True)
class TrainSettings:
    steps: int
    batch_size: int
    save_every: int
    num_workers: int
    device: str
    precision: str  # bf16 | fp16 | fp32
    seed: int = 0
    log_every: int = 50
    chunk_size: int = 50  # actions predicted per decision, only the first is done in game

    def problems(self) -> list[str]:
        found = []
        for name in ("steps", "batch_size", "save_every", "log_every", "chunk_size"):
            if getattr(self, name) < 1:
                found.append(f"{name} must be at least 1, not {getattr(self, name)}")
        if self.num_workers < 0:
            found.append(f"num_workers must be at least 0, not {self.num_workers}")
        if self.precision not in MIXED_PRECISION:
            found.append(f"precision must be one of {', '.join(MIXED_PRECISION)}, not {self.precision!r}")
        return found


def train_options(
    dataset_root: Path, base_model: str, output_dir: Path, settings: TrainSettings
) -> list[str]:
    name = read_export(dataset_root)["name"]
    return [
        f"--dataset.repo_id=local/{name}",
        f"--dataset.root={dataset_root}",
        f"--policy.path={base_model}",
        f"--policy.device={settings.device}",
        "--policy.push_to_hub=false",
        "--policy.n_action_steps=1",  # a new decision every step
        f"--policy.chunk_size={settings.chunk_size}",
        f"--rename_map={json.dumps(RENAME)}",
        f"--accelerator.mixed_precision={MIXED_PRECISION[settings.precision]}",
        f"--output_dir={output_dir}",
        f"--steps={settings.steps}",
        f"--batch_size={settings.batch_size}",
        f"--num_workers={settings.num_workers}",
        f"--save_freq={settings.save_every}",
        f"--log_freq={settings.log_every}",
        f"--seed={settings.seed}",
    ]


def base_model_path() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(BASE_MODEL, allow_patterns=["*.json", "*.safetensors"])


def train(
    folder: Path,
    dataset_root: Path,
    settings: TrainSettings,
    meta: dict,
    on_line: Callable[[str], None] | None = None,
) -> dict:
    found = settings.problems()
    if found:
        raise ValueError("bad training settings:\n- " + "\n- ".join(found))
    folder.mkdir(parents=True, exist_ok=False)
    options = train_options(dataset_root, base_model_path(), folder / OUTPUT, settings)
    meta = {
        **meta,
        "dataset": str(dataset_root),
        "export": read_export(dataset_root),
        "settings": asdict(settings),
    }
    meta["options"] = options
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    command = [sys.executable, "-m", "openra_agent.policies.train", *options]
    with (folder / LOG).open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            if on_line is not None:
                on_line(line.rstrip("\n"))
        code = process.wait()
    summary = log_summary((folder / LOG).read_text(encoding="utf-8"))
    summary["exit"] = code
    summary["checkpoints"] = [str(path) for path in checkpoints(folder)]
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if code != 0:
        raise RuntimeError(f"lerobot-train failed (exit {code}); see {folder / LOG}")
    return summary


def log_summary(log: str) -> dict:
    update = [float(value) for value in re.findall(r"updt_s:\s*([0-9.]+)", log)]
    loss = [float(value) for value in re.findall(r"loss:\s*([0-9.]+)", log)]
    memory = [float(value) for value in re.findall(r"mem_gb:\s*([0-9.]+)", log)]
    return {
        "seconds_per_step": update[-1] if update else None,
        "loss_first_last": [loss[0], loss[-1]] if loss else None,
        "losses": loss,
        "peak_gpu_gb": max(memory) if memory else None,
    }


def checkpoints(folder: Path) -> list[Path]:
    root = folder / OUTPUT / "checkpoints"
    if not root.is_dir():
        return []
    steps = sorted((path for path in root.iterdir() if path.name.isdigit()), key=lambda path: int(path.name))
    return [path / "pretrained_model" for path in steps]


def _train_with_link_fallback(options: Sequence[str]) -> None:
    from lerobot.common import train_utils
    from lerobot.scripts import lerobot_train

    def update_last_checkpoint(checkpoint_dir: Path) -> None:
        last = checkpoint_dir.parent / train_utils.LAST_CHECKPOINT_LINK
        if last.is_symlink() or last.is_junction():
            last.unlink() if last.is_symlink() else last.rmdir()
        try:
            last.symlink_to(checkpoint_dir.relative_to(checkpoint_dir.parent))
        except OSError:
            if sys.platform != "win32":
                raise
            import _winapi

            _winapi.CreateJunction(str(checkpoint_dir.resolve()), str(last))

    train_utils.update_last_checkpoint = update_last_checkpoint
    lerobot_train.update_last_checkpoint = update_last_checkpoint
    sys.argv = ["lerobot-train", *options]
    lerobot_train.main()


if __name__ == "__main__":
    _train_with_link_fallback(sys.argv[1:])
