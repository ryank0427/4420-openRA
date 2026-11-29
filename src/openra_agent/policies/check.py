"""
checks how close a trained checkpoint's actions are to the teacher's labels
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from openra_agent.policies.export import ACTION, MAP_IMAGE, STATE, TACTICAL_IMAGE, read_export
from openra_agent.squads.action import SquadAction, SquadVerb, decode

NEAR = 0.1  # an attack-move counts as near when x and y are each within this share of the map


@dataclass
class CheckResult:
    frames: int = 0
    verbs: int = 0  # the verb matched
    attacks: int = 0  # frames whose label is ATTACK
    targets: int = 0  # of those, the target matched
    moves: int = 0  # frames whose label is ATTACK_MOVE
    near: int = 0  # of those, x and y each within NEAR
    move_distance: float = 0.0  # summed |dx| + |dy| over the moves, as shares of the map
    label_verbs: Counter = field(default_factory=Counter)
    predicted_verbs: Counter = field(default_factory=Counter)
    label_targets: Counter = field(default_factory=Counter)

    def add(self, predicted: SquadAction, label: SquadAction) -> None:
        self.frames += 1
        self.verbs += predicted.verb is label.verb
        self.label_verbs[label.verb.name] += 1
        self.predicted_verbs[predicted.verb.name] += 1
        if label.verb is SquadVerb.ATTACK:
            self.attacks += 1
            self.targets += predicted.target == label.target
            self.label_targets[label.target] += 1
        if label.verb is SquadVerb.ATTACK_MOVE:
            dx, dy = abs(predicted.x - label.x), abs(predicted.y - label.y)
            self.moves += 1
            self.near += dx <= NEAR and dy <= NEAR
            self.move_distance += dx + dy

    def to_dict(self) -> dict:
        return {
            "frames": self.frames,
            "verb_accuracy": _share(self.verbs, self.frames),
            "verb_baseline": _share(max(self.label_verbs.values(), default=0), self.frames),
            "target_accuracy": _share(self.targets, self.attacks),
            "target_baseline": _share(max(self.label_targets.values(), default=0), self.attacks),
            "moves_near": _share(self.near, self.moves),
            "move_distance": round(self.move_distance / self.moves, 3) if self.moves else None,
            "label_verbs": dict(self.label_verbs),
            "predicted_verbs": dict(self.predicted_verbs),
        }

    def text(self) -> str:
        d = self.to_dict()
        verbs = _percent(d["verb_accuracy"]), _percent(d["verb_baseline"])
        targets = _percent(d["target_accuracy"]), _percent(d["target_baseline"])
        return "\n".join(
            [
                f"frames: {self.frames}",
                f"verb matches the label: {verbs[0]} (always the commonest: {verbs[1]})",
                f"target matches, for attacks: {targets[0]} (always the commonest: {targets[1]})",
                f"attack-moves within {NEAR:.0%} of the map in x and y: {_percent(d['moves_near'])}",
                f"attack-moves' mean |dx| + |dy|: {d['move_distance']}",
                f"labels by verb: {d['label_verbs']}",
                f"predicted by verb: {d['predicted_verbs']}",
            ]
        )


def check(
    checkpoint: Path, dataset_root: Path, frames: int, device: str = "cuda", precision: str = "bf16"
) -> CheckResult:
    """plays `frames` frames spread evenly through the dataset through the checkpoint"""
    import torch
    from lerobot.datasets import LeRobotDataset
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    name = read_export(dataset_root)["name"]
    dataset = LeRobotDataset(f"local/{name}", root=dataset_root)
    policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=checkpoint)
    autocast = precision in ("bf16", "fp16") and device == "cuda"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    total = len(dataset)
    picks = (
        sorted({round(i * total / frames) for i in range(frames)} - {total})
        if frames < total
        else range(total)
    )
    result = CheckResult()
    for index in picks:
        item = dataset[index]
        batch = {key: item[key].unsqueeze(0).to(device) for key in (MAP_IMAGE, TACTICAL_IMAGE, STATE)}
        batch["task"] = [item["task"]]
        policy.reset()
        with torch.inference_mode(), torch.autocast(device, dtype=dtype, enabled=autocast):
            action = postprocessor(policy.select_action(preprocessor(batch)))
        predicted = decode(action.float().cpu().reshape(-1).tolist())
        result.add(predicted, decode(item[ACTION].tolist()))
    return result


def _share(count: int, total: int) -> float | None:
    return round(count / total, 3) if total else None


def _percent(share: float | None) -> str:
    return "n/a" if share is None else f"{share:.0%}"
