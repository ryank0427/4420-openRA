"""
draws a squad's view as an image for the VLA
draws one picture of the entire map, draws another zoomed in to the area directly around a squad
"""

from dataclasses import dataclass

from PIL import Image, ImageDraw

from openra_agent.battle.terrain import blocked_cells
from openra_agent.battle.units import INFANTRY
from openra_agent.core.types import Unit
from openra_agent.squads.observation import SquadObservation

IMAGE_VERSION = 1  # change if image drawing methods change
IMAGE_SIZE = 256
TACTICAL_CELLS = 24

OFF_MAP = (120, 120, 120)
GROUND = (235, 230, 215)
TREE = (30, 110, 40)
WATER = (150, 190, 235)
OWN = (30, 80, 230)
ENEMY = (215, 30, 30)
OBJECTIVE = (200, 0, 200)
OWN_HEALTH = (0, 170, 60)
ENEMY_HEALTH = (255, 150, 0)
MISSING_HEALTH = (60, 60, 60)


@dataclass(frozen=True)
class ViewSpec:
    name: str
    size: int = IMAGE_SIZE
    cells: int | None = None  # number of cells from squad center to edge of picture, None is the whole map


MAP_VIEW = ViewSpec("map")
TACTICAL_VIEW = ViewSpec("tactical", cells=TACTICAL_CELLS)


@dataclass(frozen=True)
class Frame:

    origin_x: float
    origin_y: float
    scale: float  # pixels per cell
    offset_x: float = 0.0
    offset_y: float = 0.0

    def pixel(self, x: float, y: float) -> tuple[float, float]:
        return self.offset_x + (x - self.origin_x) * self.scale, self.offset_y + (
            y - self.origin_y
        ) * self.scale

    def cell_box(self, x: int, y: int) -> tuple[float, float, float, float]:
        left, top = self.pixel(x, y)
        return left, top, left + self.scale - 1, top + self.scale - 1

    def center(self, x: int, y: int) -> tuple[float, float]:
        return self.pixel(x + 0.5, y + 0.5)


def frame(view: SquadObservation, spec: ViewSpec) -> Frame:
    width, height = view.map_width, view.map_height
    if spec.cells is None:
        scale = spec.size / max(width, height)
        return Frame(0.0, 0.0, scale, (spec.size - width * scale) / 2, (spec.size - height * scale) / 2)
    x, y = squad_center(view)
    return Frame(x - spec.cells / 2, y - spec.cells / 2, spec.size / spec.cells)


def squad_center(view: SquadObservation) -> tuple[float, float]:
    units = view.own_units
    if not units:
        return view.map_width / 2, view.map_height / 2
    return (
        sum(u.cell_x for u in units) / len(units) + 0.5,
        sum(u.cell_y for u in units) / len(units) + 0.5,
    )


def render(view: SquadObservation, spec: ViewSpec) -> Image.Image:
    if not isinstance(view, SquadObservation):
        raise TypeError(f"render draws a squad's SquadObservation, not {type(view).__name__}")
    where = frame(view, spec)
    image = Image.new("RGB", (spec.size, spec.size), OFF_MAP)
    draw = ImageDraw.Draw(image)
    left, top = where.pixel(0, 0)
    right, bottom = where.pixel(view.map_width, view.map_height)
    draw.rectangle((left, top, right - 1, bottom - 1), fill=GROUND)
    for x, y in view.terrain.water:
        draw.rectangle(where.cell_box(x, y), fill=WATER)
    for tree in view.terrain.trees:
        for x, y in blocked_cells(tree):
            draw.rectangle(where.cell_box(x, y), fill=TREE)
    objective = view.objective
    if objective.has_position:
        cx, cy = where.center(objective.x, objective.y)
        radius = 1.5 * where.scale
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=OBJECTIVE, width=2)
    radius = max(2.5, 0.45 * where.scale)
    for seen in view.remembered:
        if seen is not None:
            _unit(draw, where, seen.unit, radius, outline=ENEMY)
    for unit in view.enemy_units:
        _unit(draw, where, unit, radius, fill=ENEMY)
        _health(draw, where, unit, radius, ENEMY_HEALTH)
    for unit in view.own_units:
        _unit(draw, where, unit, radius, fill=OWN)
        _health(draw, where, unit, radius, OWN_HEALTH)
    return image


def _unit(
    draw: ImageDraw.ImageDraw, where: Frame, unit: Unit, radius: float, fill=None, outline=None
) -> None:
    """infantry are circles, vehicles are squares"""
    cx, cy = where.center(unit.cell_x, unit.cell_y)
    box = (cx - radius, cy - radius, cx + radius, cy + radius)
    shape = draw.ellipse if unit.type in INFANTRY else draw.rectangle
    shape(box, fill=fill, outline=outline, width=1 if fill is not None else 2)


def _health(draw: ImageDraw.ImageDraw, where: Frame, unit: Unit, radius: float, colour) -> None:
    cx, cy = where.center(unit.cell_x, unit.cell_y)
    height = max(2.0, 0.2 * where.scale)
    left, right = cx - radius - 1, cx + radius + 1
    bottom = cy - radius - 2
    top = bottom - height
    draw.rectangle((left, top, right, bottom), fill=MISSING_HEALTH)
    filled = left + (right - left) * max(0.0, min(unit.hp, 1.0))
    if filled > left:
        draw.rectangle((left, top, filled, bottom), fill=colour)
