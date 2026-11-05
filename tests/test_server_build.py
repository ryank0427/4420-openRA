from pathlib import Path

import pytest

from openra_agent.server.build import (
    ENGINE_PATCHES_DIR,
    Pins,
    build_command,
    image_tag,
    load_pins,
    patch_files,
    patches_hash,
)


def test_repository_pins_and_patches():
    pins = load_pins()
    assert pins.openra_rl_commit.startswith("5dadd449c9") and pins.openra_commit.startswith("8a5d224223")
    names = [patch.name[:4] for patch in patch_files()]
    assert names == ["0001", "0002", "0003", "0004", "0005", "0006"]
    assert [patch.name[:4] for patch in patch_files(ENGINE_PATCHES_DIR)] == [
        "0001",
        "0002",
        "0003",
        "0004",
        "0005",
    ]


def test_patches_are_stored_with_lf_line_endings():
    for patch in patch_files() + patch_files(ENGINE_PATCHES_DIR):
        assert b"\r\n" not in patch.read_bytes().replace(b"\r\n\\ No newline", b""), patch.name


def test_short_pins_are_refused(tmp_path):
    pins = tmp_path / "pins.yaml"
    pins.write_text("openra_rl: {repo: r, commit: abc}\nopenra: {repo: r, commit: def}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="40-character"):
        load_pins(pins)


def test_tag_names_both_commits_and_the_patches(tmp_path):
    pins = Pins("rl-repo", "a" * 40, "openra-repo", "b" * 40)
    first = tmp_path / "0001-x.patch"
    first.write_bytes(b"one")
    tag = image_tag("ghcr.io/me/openra-rl", pins, [first])
    assert tag.startswith("ghcr.io/me/openra-rl:aaaaaaaa-bbbbbbbb-p")
    before = patches_hash([first])
    first.write_bytes(b"two")
    assert patches_hash([first]) != before


def test_an_arm64_tag_differs_so_pushing_it_cannot_move_the_amd64_tag(tmp_path):
    pins = Pins("rl-repo", "a" * 40, "openra-repo", "b" * 40)
    patch = tmp_path / "0001-x.patch"
    patch.write_bytes(b"one")
    amd64 = image_tag("repo", pins, [patch], "linux/amd64")
    assert image_tag("repo", pins, [patch]) == amd64
    assert image_tag("repo", pins, [patch], "linux/arm64") == f"{amd64}-arm64"


def test_build_command_passes_the_openra_pin_and_labels():
    pins = Pins("rl-repo", "a" * 40, "openra-repo", "b" * 40)
    command = build_command(Path("src"), "repo:tag", pins, [], "linux/amd64")
    assert command[:4] == ["docker", "build", "--platform", "linux/amd64"]
    assert f"OPENRA_COMMIT={'b' * 40}" in command and "OPENRA_REPO=openra-repo" in command
    assert f"org.opencontainers.image.revision={'a' * 40}" in command
    assert command[-3:] == ["--tag", "repo:tag", "src"]
