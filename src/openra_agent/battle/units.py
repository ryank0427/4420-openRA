"""
defines names and cost of each unit
names of types of units match openRA
"""

from collections.abc import Iterable, Mapping
from types import MappingProxyType

UNIT_TYPES: tuple[str, ...] = (
    "e1",
    "e2",
    "e3",
    "e4",
    "e6",
    "e7",
    "dog",
    "medi",
    "spy",
    "shok",
    "1tnk",
    "2tnk",
    "3tnk",
    "4tnk",
    "jeep",
    "apc",
    "arty",
    "v2rl",
    "ftrk",
    "ttnk",
    "ctnk",
    "harv",
    "mcv",
)

INFANTRY: tuple[str, ...] = (
    "e1",
    "e2",
    "e3",
    "e4",
    "e6",
    "e7",
    "dog",
    "medi",
    "spy",
    "shok",
)  # the rest are vehicles

# unit type: build cost
COSTS: Mapping[str, int] = MappingProxyType(
    {
        "e1": 100,
        "e2": 150,
        "e3": 300,
        "e4": 300,
        "e6": 400,
        "e7": 1800,
        "dog": 200,
        "medi": 200,
        "spy": 500,
        "shok": 350,
        "1tnk": 700,
        "2tnk": 850,
        "3tnk": 1150,
        "4tnk": 2000,
        "jeep": 500,
        "apc": 850,
        "arty": 850,
        "v2rl": 900,
        "ftrk": 600,
        "ttnk": 1350,
        "ctnk": 1350,
    }
)


def army_cost(types: Iterable[str]) -> int:
    """total build cost of these units"""
    types = list(types)
    unknown = list(dict.fromkeys(t for t in types if t not in COSTS))
    if unknown:
        plural = "s" if len(unknown) > 1 else ""
        raise ValueError(f"unknown unit type{plural}: {', '.join(map(repr, unknown))}")
    return sum(COSTS[t] for t in types)
