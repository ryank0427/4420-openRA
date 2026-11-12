import io
import struct
import zipfile

import pytest

from openra_agent.battle.examples import small_battle
from openra_agent.battle.oramap import map_bin, write_oramap
from openra_agent.battle.scenario import EnemyControl, Scenario, UnitSpec


def test_oramap_holds_the_four_files():
    data = write_oramap(small_battle(0))
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert sorted(archive.namelist()) == ["battle.lua", "map.bin", "map.yaml", "rules.yaml"]


def test_map_bin_layout():
    data = map_bin(5, 3)
    fmt, width, height, tiles_at, heights_at, resources_at = struct.unpack_from("<BHHIII", data)
    assert (fmt, width, height, tiles_at, heights_at) == (2, 5, 3, 17, 0)
    assert resources_at == 17 + 3 * 15
    assert len(data) == 17 + 3 * 15 + 2 * 15
    template, index = struct.unpack_from("<HB", data, tiles_at)
    assert template == 255 and 0 <= index < 16


def test_both_spawn_points_are_at_our_centre():
    scenario = Scenario("t", 20, 12, [UnitSpec("e1", 3, 5), UnitSpec("e1", 6, 8)], [UnitSpec("e3", 15, 5)])
    with zipfile.ZipFile(io.BytesIO(write_oramap(scenario))) as archive:
        lines = archive.read("map.yaml").decode().splitlines()
    spawns = [index for index, line in enumerate(lines) if line.endswith(": mpspawn")]
    assert len(spawns) == 2
    assert [lines[index + 2] for index in spawns] == ["\t\tLocation: 4,6"] * 2


def test_map_yaml_players_and_actors():
    scenario = Scenario("t", 20, 12, [UnitSpec("e1", 3, 5), UnitSpec("1tnk", 4, 6)], [UnitSpec("e3", 15, 5)])
    with zipfile.ZipFile(io.BytesIO(write_oramap(scenario))) as archive:
        text = archive.read("map.yaml").decode()
    lines = text.splitlines()
    assert "MapSize: 20,12" in lines and "Bounds: 1,1,18,10" in lines
    assert all(not line.startswith(" ") for line in lines)  # MiniYaml indents with tabs
    assert (
        "\t\tEnemies: Multi0, Enemy" in lines
    )  # our slot is the Enemy player's enemy, and the other way round
    owners = [line.split(": ")[1] for line in lines if line.startswith("\t\tOwner: ")]
    assert owners == [
        "Neutral",
        "Neutral",
        "Multi1",
        "Multi1",
        "Enemy",
    ]  # spawns, then own units in slot order
    assert "\tActor2: e1" in lines and "\tActor3: 1tnk" in lines and "\tActor4: e3" in lines


@pytest.mark.parametrize(("control", "hunts"), [(EnemyControl.HUNT, "true"), (EnemyControl.HOLD, "false")])
def test_lua_and_rules(control, hunts):
    with zipfile.ZipFile(
        io.BytesIO(write_oramap(small_battle(1, fog=True, enemy_control=control)))
    ) as archive:
        assert archive.read("battle.lua").decode().startswith(f"local hunt = {hunts}\n")
        rules = archive.read("rules.yaml").decode()
    assert "\t-SpawnStartingUnits:" in rules and "\t\tShortGameCheckboxEnabled: False" in rules
    assert "\t\tFogCheckboxEnabled: True" in rules and "\t\tExploredMapCheckboxEnabled: False" in rules


def test_units_on_the_border_or_a_missing_side_are_refused():
    edge = Scenario("t", 20, 12, [UnitSpec("e1", 0, 5)], [UnitSpec("e1", 15, 5)])
    with pytest.raises(ValueError, match="bounds"):
        write_oramap(edge)
    lonely = Scenario("t", 20, 12, [UnitSpec("e1", 3, 5)])
    with pytest.raises(ValueError, match="each side"):
        write_oramap(lonely)


def test_a_unit_faces_the_other_side_unless_told_otherwise():
    scenario = Scenario(
        "t", 20, 12, [UnitSpec("e1", 3, 5, facing=0), UnitSpec("e1", 4, 5)], [UnitSpec("e3", 15, 5)]
    )
    with zipfile.ZipFile(io.BytesIO(write_oramap(scenario))) as archive:
        lines = archive.read("map.yaml").decode().splitlines()
    assert [line for line in lines if "Facing" in line] == [
        "\t\tFacing: 0",
        "\t\tFacing: 768",
        "\t\tFacing: 256",
    ]
