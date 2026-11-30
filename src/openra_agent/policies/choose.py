"""
chooses a training run's best checkpoint by playing each one on the validation suite (val_v1)
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

CHOSEN = "chosen.json"  # written into the training run


@dataclass(frozen=True)
class CheckpointResult:
    checkpoint: str  # its pretrained_model folder
    label: str
    step: int
    win: int
    draw: int
    lose: int
    failed: int  # battles that couldn't be played
    run: str  # the oa eval run folder holding its results
    check: dict | None = None  # its held-out check, when one was run


def rank_key(result: CheckpointResult) -> tuple[int, int, int]:
    return -result.win, result.lose, result.step


def best(results: list[CheckpointResult]) -> CheckpointResult:
    if not results:
        raise ValueError("no checkpoints were played")
    return min(results, key=rank_key)


def table(results: list[CheckpointResult], chosen: CheckpointResult) -> str:
    lines = ["step    win draw lose failed  verb   target  checkpoint"]
    for r in sorted(results, key=lambda result: result.step):
        verb = _percent(r.check.get("verb_accuracy")) if r.check else "-"
        target = _percent(r.check.get("target_accuracy")) if r.check else "-"
        mark = "  <- chosen" if r is chosen else ""
        lines.append(
            f"{r.step:>6} {r.win:>4} {r.draw:>4} {r.lose:>4} {r.failed:>6} {verb:>5} {target:>7}  {r.label}{mark}"
        )
    return "\n".join(lines)


def save_choice(
    train_run: Path, suite: dict, results: list[CheckpointResult], chosen: CheckpointResult
) -> Path:
    path = train_run / CHOSEN
    data = {"suite": suite, "chosen": asdict(chosen), "results": [asdict(r) for r in results]}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def step_of(checkpoint: Path) -> int:
    folder = checkpoint.parent if checkpoint.name == "pretrained_model" else checkpoint
    return int(folder.name) if folder.name.isdigit() else 0


def _percent(share: float | None) -> str:
    return "-" if share is None else f"{share:.0%}"
