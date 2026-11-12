"""
trees and the cells they block
for openRA:
    trees are actors
    water is terrain
"""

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