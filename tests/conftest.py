"""Shared pytest setup: tests marked `live` (they need the running Postgres / Qdrant / Ollama or
the network, or export the live index) only run with RUN_LIVE_TESTS=1."""

from __future__ import annotations

import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs live services or network; run with RUN_LIVE_TESTS=1")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("RUN_LIVE_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="live test: set RUN_LIVE_TESTS=1 to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
