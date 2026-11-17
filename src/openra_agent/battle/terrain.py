"""
trees and the cells they block + random terrain for generated battles
for openRA:
    trees are actors
    water is terrain
"""

import random
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from openra_agent.battle.scenario import Cell, TreeSpec

# tree types and the cells they block from openRA
TREE_FOOTPRINTS: dict[str, str] = {
    **dict.fromkeys(("t01", "t02", "t03", "t04", "t05", "t06", "t07", "t12", "t13", "t16", "t17"), "__ x_"),
    "t08": "x_",
    "t10": "__ xx",
    "t11": "__ xx",
    "t14": "___ xx_",
    "t15": "___ xx_",
    "tc01": "___ xx_",
    "tc02": "_x_ xx_",
    "tc03": "xx_ xx_",
    "tc04": "____ xxx_ x___",
    "tc05": "__x_ xxx_ _xx_",
}


def footprint(tree: TreeSpec) -> list[Cell]:
    """every cell in the tree's footprint"""
    rows = TREE_FOOTPRINTS[tree.type].split()
    return [(tree.x + dx, tree.y + dy) for dy, row in enumerate(rows) for dx in range(len(row))]


def blocked_cells(tree: TreeSpec) -> list[Cell]:
    rows = TREE_FOOTPRINTS[tree.type].split()
    return [
        (tree.x + dx, tree.y + dy)
        for dy, row in enumerate(rows)
        for dx, mark in enumerate(row)
        if mark == "x"
    ]


Range = tuple[int, int]  # (min, max), both included

TREE_TYPES = ("t01", "t02", "t05", "t06", "t08", "t10", "t16", "tc01", "tc02", "tc03", "tc04", "tc05")
TRIES = 200  # max attempts to find a valid location on map for a piece of terrain before giving up
TREE_TRIES = 30  # max attempts to find a valid location for a tree within a forest
FOREST_RADIUS = 3  # max distance trees will be placed from forest center
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))

# terrain minimum values
_RANGES = {
    "rivers": 0,
    "river_width": 1,
    "crossings": 1,
    "crossing_width": 1,
    "lakes": 0,
    "lake_size": 1,
    "forests": 0,
    "forest_size": 1,
    "trees": 0,
}


@dataclass(frozen=True)
class TerrainOptions:
    """
    how much terrain to generate
    defaults to no terrain (range of 0,0)
    """

    rivers: Range = (0, 0)
    river_width: Range = (1, 2)
    crossings: Range = (1, 2)  # gaps in each river that units can cross
    crossing_width: Range = (3, 4)
    lakes: Range = (0, 0)
    lake_size: Range = (6, 16)
    forests: Range = (0, 0)
    forest_size: Range = (3, 6)  # trees per forest
    trees: Range = (0, 0)  # single trees anywhere
    tree_types: tuple[str, ...] = TREE_TYPES

    def __post_init__(self) -> None:
        for name in _RANGES:
            value = getattr(self, name)
            if isinstance(value, list):
                object.__setattr__(self, name, tuple(value))
        if isinstance(self.tree_types, list):
            object.__setattr__(self, "tree_types", tuple(self.tree_types))
        found = option_problems(self)
        if found:
            raise ValueError("bad terrain options:\n- " + "\n- ".join(found))


@dataclass(frozen=True)
class Terrain:

    trees: tuple[TreeSpec, ...] = ()
    water: tuple[Cell, ...] = ()


def option_problems(options: TerrainOptions) -> list[str]:
    found = []
    for name, least in _RANGES.items():
        value = getattr(options, name)
        if not _is_range(value):
            found.append(f"{name} must be a (min, max) pair of whole numbers, not {value!r}")
        elif not least <= value[0] <= value[1]:
            found.append(f"{name} {value!r}: need {least} <= min <= max")
    types = options.tree_types
    if not isinstance(types, tuple) or not all(isinstance(t, str) for t in types):
        found.append(f"tree_types must be a list of tree names, not {types!r}")
        return found
    unknown = [t for t in types if t not in TREE_FOOTPRINTS]
    if unknown:
        found.append(
            f"tree_types: unknown trees {', '.join(map(repr, unknown))} (known: battle/terrain.py TREE_FOOTPRINTS)"
        )
    wants_trees = any(_is_range(value) and value[1] > 0 for value in (options.forests, options.trees))
    if not types and wants_trees:
        found.append("tree_types: forests and trees need at least one tree type")
    return found


def generate_terrain(
    rng: random.Random,
    width: int,
    height: int,
    options: TerrainOptions | None = None,
    *,
    keep_clear: Iterable[Cell] = (),
    connect: Iterable[Cell] = (),
) -> Terrain:
    options = options or TerrainOptions()
    if not (_whole(width) and _whole(height) and width >= 3 and height >= 3):
        raise ValueError(f"the map must be at least 3x3 whole cells, not {width!r}x{height!r}")
    builder = _Builder(width, height, keep_clear, connect)
    for index, count in _counted(rng, options.rivers):
        builder.place(f"river {index} of {count}", lambda: builder.river(rng, options))
    for index, count in _counted(rng, options.lakes):
        size = _pick(rng, options.lake_size)
        builder.place(f"lake {index} of {count} ({size} cells)", lambda size=size: builder.lake(rng, size))
    for index, count in _counted(rng, options.forests):
        size = _pick(rng, options.forest_size)
        builder.place(
            f"forest {index} of {count} ({size} trees)", lambda size=size: builder.forest(rng, options, size)
        )
    for index, count in _counted(rng, options.trees):
        builder.place(f"tree {index} of {count}", lambda: builder.tree(rng, options))
    return Terrain(tuple(builder.trees), tuple(builder.water))


class _Builder:

    def __init__(self, width: int, height: int, keep_clear: Iterable[Cell], connect: Iterable[Cell]) -> None:
        self.width, self.height = width, height
        self.connect = list(dict.fromkeys(tuple(cell) for cell in connect))
        outside = [cell for cell in self.connect if not self.inside(cell)]
        if outside:
            raise ValueError(f"connect cells {outside} are outside the playable area")
        self.clear = {tuple(cell) for cell in keep_clear} | set(self.connect)
        self.trees: list[TreeSpec] = []
        self.water: list[Cell] = []
        self.water_set: set[Cell] = set()
        self.shaded: set[Cell] = set()  # every cell of every tree's footprint
        self.blocked: set[Cell] = set()  # water and the cells trees block

    def inside(self, cell: Cell) -> bool:
        return 1 <= cell[0] <= self.width - 2 and 1 <= cell[1] <= self.height - 2

    def place(self, what: str, attempt) -> None:
        for _ in range(TRIES):
            feature = attempt()
            if feature is None:
                continue
            trees, water = feature
            blocked = {cell for tree in trees for cell in blocked_cells(tree)} | set(water)
            if not self._connected(self.blocked | blocked):
                continue
            self.trees += trees
            self.water += water
            self.water_set.update(water)
            self.shaded.update(cell for tree in trees for cell in footprint(tree))
            self.blocked |= blocked
            return
        raise ValueError(
            f"no room for {what} in {TRIES} tries: terrain must stay inside the playable area, off the "
            "keep_clear cells and other terrain, and leave a path between the connect cells; "
            "use less terrain or a bigger map"
        )

    def _water_fits(self, cell: Cell) -> bool:
        """water stays a cell away from other water, so lakes and rivers never merge or fill a crossing"""
        return (
            self.inside(cell)
            and cell not in self.clear
            and cell not in self.shaded
            and not any((cell[0] + dx, cell[1] + dy) in self.water_set for dx, dy in ((0, 0), *NEIGHBOURS))
        )

    def river(self, rng: random.Random, options: TerrainOptions):
        vertical = rng.random() < 0.5
        length, across = (self.height, self.width) if vertical else (self.width, self.height)
        river_width = _pick(rng, options.river_width)
        top = across - 1 - river_width  # the highest position whose band still fits
        if top < 1:
            return None
        gaps = self._gaps(rng, options, length - 2)
        if gaps is None:
            return None
        water = []
        position = previous = rng.randint(1, top)
        for along in range(1, length - 1):
            position = min(top, max(1, position + rng.choice((-1, 0, 0, 1))))
            # a band that shifts sideways also covers where it was, so nothing slips through diagonally
            band = range(min(position, previous), max(position, previous) + river_width)
            previous = position
            if along in gaps:
                continue
            water += [(side, along) if vertical else (along, side) for side in band]
        return ([], water) if all(self._water_fits(cell) for cell in water) else None

    @staticmethod
    def _gaps(rng: random.Random, options: TerrainOptions, length: int) -> set[int] | None:
        count, gap_width = _pick(rng, options.crossings), _pick(rng, options.crossing_width)
        if count * (gap_width + 1) - 1 > length:
            return None
        starts = sorted(rng.sample(range(1, length - gap_width + 2), count))
        if any(b - a <= gap_width for a, b in pairwise(starts)):
            return None
        return {start + offset for start in starts for offset in range(gap_width)}

    def lake(self, rng: random.Random, size: int):
        start = (rng.randint(1, self.width - 2), rng.randint(1, self.height - 2))
        if not self._water_fits(start):
            return None
        cells, members = [start], {start}
        for _ in range(size * 20):
            if len(cells) == size:
                return [], cells
            x, y = rng.choice(cells)
            dx, dy = rng.choice(NEIGHBOURS)
            cell = (x + dx, y + dy)
            if cell not in members and self._water_fits(cell):
                cells.append(cell)
                members.add(cell)
        return ([], cells) if len(cells) == size else None

    def _tree_fits(self, tree: TreeSpec, blocked: set[Cell]) -> bool:
        cells = footprint(tree)
        return all(
            self.inside(cell) and cell not in self.clear and cell not in self.water_set for cell in cells
        ) and not any(cell in blocked for cell in blocked_cells(tree))

    def forest(self, rng: random.Random, options: TerrainOptions, size: int):
        cx, cy = rng.randint(1, self.width - 2), rng.randint(1, self.height - 2)
        trees: list[TreeSpec] = []
        blocked = set(self.blocked)
        for _ in range(size):
            for _ in range(TREE_TRIES):
                dx, dy = (rng.randint(-FOREST_RADIUS, FOREST_RADIUS) for _ in range(2))
                tree = TreeSpec(rng.choice(options.tree_types), cx + dx, cy + dy)
                if self._tree_fits(tree, blocked):
                    trees.append(tree)
                    blocked.update(blocked_cells(tree))
                    break
            else:
                return None
        return trees, []

    def tree(self, rng: random.Random, options: TerrainOptions):
        tree = TreeSpec(
            rng.choice(options.tree_types), rng.randint(1, self.width - 2), rng.randint(1, self.height - 2)
        )
        return ([tree], []) if self._tree_fits(tree, self.blocked) else None

    def _connected(self, blocked: set[Cell]) -> bool:
        if len(self.connect) < 2:
            return True
        start = self.connect[0]
        seen, queue = {start}, deque([start])
        while queue:
            x, y = queue.popleft()
            for dx, dy in NEIGHBOURS:
                cell = (x + dx, y + dy)
                if cell not in seen and cell not in blocked and self.inside(cell):
                    seen.add(cell)
                    queue.append(cell)
        return all(cell in seen for cell in self.connect)


def _pick(rng: random.Random, value: Range) -> int:
    return rng.randint(value[0], value[1])


def _counted(rng: random.Random, value: Range) -> list[tuple[int, int]]:
    count = _pick(rng, value)
    return [(index, count) for index in range(1, count + 1)]


def _is_range(value: object) -> bool:
    return isinstance(value, tuple) and len(value) == 2 and all(_whole(v) for v in value)


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
