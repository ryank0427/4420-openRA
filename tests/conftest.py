import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--live", action="store_true", help="also run tests that need a game server (tests/live)"
    )


def pytest_collection_modifyitems(config, items):
    skip_live = pytest.mark.skip(reason="needs a game server: run with --live")
    for item in items:
        if "live" in item.keywords and not config.getoption("--live"):
            item.add_marker(skip_live)
