"""
converts and uploads generated battle scenario to memory
"""

import io
import struct
import uuid
import zipfile

from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec

CLEAR_TEMPLATE = 255
OWN_PLAYER = "Multi1"  # name
AI_SLOT = "Multi0"  # name
ENEMY_PLAYER = "Enemy"
OWN_FACING = 768  # east
ENEMY_FACING = 256  # west


def write_oramap(scenario: Scenario) -> bytes:
    _check_bounds(scenario)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("map.bin", map_bin(scenario.width, scenario.height))
        archive.writestr("map.yaml", map_yaml(scenario))
        archive.writestr("rules.yaml", rules_yaml(scenario.fog))
        archive.writestr("battle.lua", battle_lua(scenario.enemy_control))
    return buffer.getvalue()


def map_bin(width: int, height: int) -> bytes:
    cells = width * height
    header = struct.pack("<BHHIII", 2, width, height, 17, 0, 17 + 3 * cells)
    tiles = b"".join(
        struct.pack("<HB", CLEAR_TEMPLATE, (x * 7 + y * 13) % 16) for x in range(width) for y in range(height)
    )
    return header + tiles + bytes(2 * cells)


def map_yaml(scenario: Scenario) -> str:
    own, enemy = scenario.own, scenario.enemy
    lines = [
        "MapFormat: 12",
        "RequiresMod: ra",
        # maps running at the same time must have different hash values
        # changing Title or any other line below achieves this (not all lines below tested)
        f"Title: {scenario.name} {uuid.uuid4().hex[:8]}",
        "Author: openra_agent",
        "Tileset: TEMPERAT",
        f"MapSize: {scenario.width},{scenario.height}",
        f"Bounds: 1,1,{scenario.width - 2},{scenario.height - 2}",
        "Visibility: Lobby",
        "Categories: Conquest",
        "Players:",
        "\tPlayerReference@Neutral:",
        "\t\tName: Neutral",
        "\t\tOwnsWorld: True",
        "\t\tNonCombatant: True",
        "\t\tFaction: allies",
        f"\tPlayerReference@{AI_SLOT}:",
        f"\t\tName: {AI_SLOT}",
        "\t\tPlayable: True",
        "\t\tFaction: soviet",
        f"\t\tEnemies: {OWN_PLAYER}",
        f"\tPlayerReference@{OWN_PLAYER}:",
        f"\t\tName: {OWN_PLAYER}",
        "\t\tPlayable: True",
        "\t\tFaction: allies",
        f"\t\tEnemies: {AI_SLOT}, {ENEMY_PLAYER}",
        f"\tPlayerReference@{ENEMY_PLAYER}:",
        f"\t\tName: {ENEMY_PLAYER}",
        "\t\tFaction: soviet",
        f"\t\tEnemies: {OWN_PLAYER}",
        "Actors:",
    ]
    actors = [("mpspawn", "Neutral", *_centre(enemy), None), ("mpspawn", "Neutral", *_centre(own), None)]
    actors += [(spec.type, OWN_PLAYER, spec.x, spec.y, _facing(spec, OWN_FACING)) for spec in own]
    actors += [(spec.type, ENEMY_PLAYER, spec.x, spec.y, _facing(spec, ENEMY_FACING)) for spec in enemy]
    for index, (actor_type, owner, x, y, facing) in enumerate(actors):
        lines += [f"\tActor{index}: {actor_type}", f"\t\tOwner: {owner}", f"\t\tLocation: {x},{y}"]
        if facing is not None:
            lines.append(f"\t\tFacing: {facing}")
    lines += ["Rules: rules.yaml", ""]
    return "\n".join(lines)


def rules_yaml(fog: bool) -> str:
    return "\n".join(
        [
            "World:",
            "\t-SpawnStartingUnits:",
            "\t-CrateSpawner:",
            "\tMapOptions:",
            "\t\tShortGameCheckboxEnabled: False",
            "\tLuaScript:",
            "\t\tScripts: battle.lua",
            "Player:",
            "\tPlayerResources:",
            "\t\tDefaultCash: 0",
            "\tShroud:",
            f"\t\tFogCheckboxEnabled: {fog}",
            f"\t\tExploredMapCheckboxEnabled: {not fog}",
            "",
        ]
    )


def battle_lua(control: EnemyControl) -> str:
    """hold position while in combat OW hunt for opponent troops"""
    hunt = "true" if control is EnemyControl.HUNT else "false"
    return f"""local hunt = {hunt}

WorldLoaded = function()
	local enemy = Player.GetPlayer("{ENEMY_PLAYER}")
	if enemy == nil or not hunt then return end
	Utils.Do(enemy.GetActors(), function(a)
		if a.HasProperty("Hunt") then
			a.Hunt()
			Trigger.OnIdle(a, function(x) x.Hunt() end)
		end
	end)
end
"""


def _centre(specs) -> tuple[int, int]:
    return round(sum(s.x for s in specs) / len(specs)), round(sum(s.y for s in specs) / len(specs))


def _facing(spec: UnitSpec, default: int) -> int:
    return default if spec.facing is None else spec.facing


def _check_bounds(scenario: Scenario) -> None:
    if not scenario.own or not scenario.enemy:
        raise ValueError(
            f"scenario {scenario.name!r}: each side needs at least one unit"
        )
    for spec in (*scenario.own, *scenario.enemy):
        if not (1 <= spec.x <= scenario.width - 2 and 1 <= spec.y <= scenario.height - 2):
            raise ValueError(f"scenario {scenario.name!r}: {spec} is outside the bounds of the map")
