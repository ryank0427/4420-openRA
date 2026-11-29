"""
describes squad agent VLA input types/shape
"""

from dataclasses import dataclass

from PIL import Image

from openra_agent.render.state_vector import STATE_VERSION, state_vector
from openra_agent.render.views import IMAGE_VERSION, MAP_VIEW, TACTICAL_VIEW, render
from openra_agent.squads.action import ACTION_VERSION
from openra_agent.squads.objectives import OBJECTIVE_VERSION, instruction_text
from openra_agent.squads.observation import SquadObservation


@dataclass(frozen=True)
class SquadInputs:
    state: list[float]
    map_image: Image.Image  # the whole map
    tactical_image: Image.Image  # the cells around the squad
    instruction: str


def squad_inputs(view: SquadObservation) -> SquadInputs:
    return SquadInputs(
        state_vector(view),
        render(view, MAP_VIEW),
        render(view, TACTICAL_VIEW),
        instruction_text(view.objective),
    )


def input_formats() -> dict[str, int]:
    return {
        "state": STATE_VERSION,
        "image": IMAGE_VERSION,
        "objective": OBJECTIVE_VERSION,
        "action": ACTION_VERSION,
    }
