"""Shared fixtures for the Falken test suite."""

import sqlite3
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def tmp_db(tmp_path):
    """Return a path to a temporary SQLite database file."""
    return str(tmp_path / "test_map.db")


@pytest.fixture
def game_room_text():
    """Sample game text containing a room description with exits."""
    return (
        "Landing Pad\n"
        "   The landing pad is a flat expanse of reinforite,\n"
        "   scarred by the ion trails of countless shuttles.\n"
        "You can see two exits: north and out.\n"
    )


@pytest.fixture
def game_room_text_multi_exits():
    """Sample game text with multiple exits including 'and'."""
    return (
        "Spaceport Concourse\n"
        "   A wide open area bustling with travellers.\n"
        "You can see these exits: north, east, south, and west.\n"
    )
