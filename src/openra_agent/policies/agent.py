"""
a trained SmolVLA checkpoint playing as a squad agent
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from openra_agent.core.interfaces import Agent, LayerAction, Memory
from openra_agent.core.types import Observation
from openra_agent.policies.export import MAP_IMAGE, STATE, TACTICAL_IMAGE
from openra_agent.render.inputs import SquadInputs, squad_inputs
from openra_agent.squads.action import decode
from openra_agent.squads.observation import SquadObservation

PRECISIONS = ("bf16", "fp16", "fp32")


class Policy(Protocol):
    def decide(self, inputs: SquadInputs) -> Sequence[float]: ...


class VLAAgent(Agent):
    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def act(self, state: Observation, memory: Memory) -> LayerAction:
        if not isinstance(state, SquadObservation):
            raise TypeError(
                f"VLAAgent plays one squad's SquadObservation, not {type(state).__name__}: wrap it in SquadManager"
            )
        return decode(self.policy.decide(squad_inputs(state)))


def input_tensors(inputs: SquadInputs) -> dict:
    import numpy as np
    import torch

    def image(picture) -> torch.Tensor:
        pixels = torch.from_numpy(np.asarray(picture, dtype=np.uint8).copy())
        return (pixels.permute(2, 0, 1).float() / 255).unsqueeze(0)

    return {
        MAP_IMAGE: image(inputs.map_image),
        TACTICAL_IMAGE: image(inputs.tactical_image),
        STATE: torch.tensor(inputs.state, dtype=torch.float32).unsqueeze(0),
        "task": [inputs.instruction],
    }


class VLAPolicy:

    def __init__(self, checkpoint: Path, device: str = "cuda", precision: str = "bf16") -> None:
        import torch
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}, not {precision!r}")
        self.checkpoint = checkpoint
        self.device = device
        self.autocast = precision != "fp32" and device == "cuda"
        self.dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        self.model = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.model.config, pretrained_path=checkpoint
        )

    def decide(self, inputs: SquadInputs) -> list[float]:
        import torch

        batch = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in input_tensors(inputs).items()
        }
        self.model.reset()  # one model serves every squad: no queued actions carry over
        with torch.inference_mode(), torch.autocast(self.device, dtype=self.dtype, enabled=self.autocast):
            action = self.postprocessor(self.model.select_action(self.preprocessor(batch)))
        return action.float().cpu().reshape(-1).tolist()


def checkpoint_path(name: str) -> Path:
    path = Path(name.removeprefix("vla:"))
    if (path / "pretrained_model").is_dir():
        path = path / "pretrained_model"
    if not (path / "config.json").is_file():
        raise ValueError(f"{path} isn't a checkpoint: give a pretrained_model folder from oa train")
    return path


def checkpoint_label(name: str) -> str:
    path = Path(name.removeprefix("vla:"))
    parts = path.parts
    if "checkpoints" in parts:
        index = parts.index("checkpoints")
        step = parts[index + 1] if index + 1 < len(parts) else ""
        run = parts[index - 2] if index >= 2 else ""  # data/train/<run>/lerobot/checkpoints/<step>
        return "-".join(part for part in ("vla", run.split("_", 1)[-1], step.lstrip("0") or step) if part)
    return "vla-" + (path.parent.name if path.name == "pretrained_model" else path.name)


def vla_settings() -> tuple[str, str]:
    """
    device and precision from the vla config
    """
    import torch

    from openra_agent.core.config import load_config

    config = load_config()
    device, precision = config.get("vla.device"), config.get("vla.precision")
    if device == "cuda" and precision == "fp32" and torch.cuda.is_bf16_supported(including_emulation=False):
        precision = "bf16"
    return device, precision
