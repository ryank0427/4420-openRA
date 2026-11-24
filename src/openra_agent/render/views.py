"""
creates image from state for VLM
"""
from PIL import Image, ImageDraw
from dataclasses import dataclass
from openra_agent.core.types import Observation

@dataclass(frozen=True)
class ViewSpec:
    name: str
    size: int  # pixels per side of square image
    cells: int | None = None  # width of square in number of cells shown
    center_x: float | None = None
    center_y: float | None = None


def render(state: Observation, view: ViewSpec) -> Image.Image:
    image = Image.new("RGB", (view.size, view.size), "white")
    draw = ImageDraw.Draw(image)

    if view.cells is None:
        start_x = 0
        start_y = 0
        width = state.map_width
        height = state.map_height
    else:
        width = view.cells
        height = view.cells
        if view.center_x is not None:
            center_x = view.center_x
        else:
            center_x = state.map_width / 2

        if view.center_y is not None:
            center_y = view.center_y
        else:
            center_y = state.map_height / 2

        start_x = center_x - width / 2
        start_y = center_y - height / 2

    cell_width = view.size / width
    cell_height = view.size / height

    for unit in state.own_units:
        x = int((unit.cell_x - start_x + 0.5) * cell_width)
        y = int((unit.cell_y - start_y + 0.5) * cell_height)

        if "infantry" in unit.type.lower():
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="blue")
        else:
            draw.rectangle((x - 4, y - 4, x + 4, y + 4), fill="blue")

        # Draw Health Bar above friendly unit
        bar_width = 12
        bar_height = 3
        bar_x = x - bar_width // 2
        bar_y = y - 10

        # Gray background represents missing health
        draw.rectangle(
            (bar_x, bar_y, bar_x + bar_width - 1, bar_y + bar_height - 1),
            fill="gray"
        )

        # Green represents remaining health
        health_width = int(bar_width * max(0, min(unit.hp, 1)))

        if health_width > 0:
            draw.rectangle(
                (bar_x, bar_y, bar_x + health_width - 1, bar_y + bar_height - 1),
                fill="green"
            )

    for unit in state.enemy_units:
        x = int((unit.cell_x - start_x + 0.5) * cell_width)
        y = int((unit.cell_y - start_y + 0.5) * cell_height)
        if "infantry" in unit.type.lower():
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="red")
        else:
            draw.rectangle((x - 4, y - 4, x + 4, y + 4), fill="red")

        # Draw health bar above enemy unit
        bar_width = 12
        bar_height = 3
        bar_x = x - bar_width // 2
        bar_y = y - 10

        # Gray background represents missing health
        draw.rectangle(
            (bar_x, bar_y, bar_x + bar_width - 1, bar_y + bar_height - 1),
            fill="gray"
        )

        # Green represents remaining health
        health_width = int(bar_width * max(0, min(unit.hp, 1)))

        if health_width > 0:
            draw.rectangle(
                (bar_x, bar_y, bar_x + health_width - 1, bar_y + bar_height - 1),
                fill="green"
            )

    return image
