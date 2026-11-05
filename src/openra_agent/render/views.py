"""
creates image from state for VLM
"""

from dataclasses import dataclass

from openra_agent.core.types import Observation


@dataclass(frozen=True)
class ViewSpec:
    name: str
    size: int  # pixels per side of square image
    cells: int | None = None  # width of square in number of cells shown


def render(state: Observation, view: ViewSpec):
    raise NotImplementedError("Not built yet")
