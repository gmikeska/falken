"""Tests for location.py — room parsing, DB persistence, and location tracking."""

import json
import sqlite3

import pytest

from location import (
    Location,
    LocationDB,
    LocationTracker,
    parse_room,
    parse_room_entities,
    _command_to_direction,
    COMMAND_TO_DIRECTION,
    DIRECTION_INVERSE,
    EXITS_RE,
)


# ── parse_room ───────────────────────────────────────────────────────


class TestParseRoom:
    def test_basic_room(self, game_room_text):
        result = parse_room(game_room_text)
        assert result is not None
        name, exits, description = result
        assert name == "Landing Pad"
        assert exits == ["north", "out"]
        assert "landing pad" in description.lower() and "reinforite" in description.lower()

    def test_multi_exit_room(self, game_room_text_multi_exits):
        result = parse_room(game_room_text_multi_exits)
        assert result is not None
        name, exits, description = result
        assert name == "Spaceport Concourse"
        assert exits == ["north", "east", "south", "west"]
        assert "bustling" in description.lower()

    def test_single_exit(self):
        text = (
            "Dead End\n"
            "   A narrow alley with nowhere to go but back.\n"
            "You can see one exit: south.\n"
        )
        result = parse_room(text)
        assert result is not None
        name, exits, description = result
        assert name == "Dead End"
        assert exits == ["south"]
        assert "narrow alley" in description

    def test_no_room_description(self):
        text = "You pick up the gold coin.\nYou now have 100 groats.\n"
        assert parse_room(text) is None

    def test_exits_with_and(self):
        text = (
            "Crossroads\n"
            "You can see these exits: north, south, east, and west.\n"
        )
        result = parse_room(text)
        assert result is not None
        _, exits, _ = result
        assert exits == ["north", "south", "east", "west"]

    def test_two_exits_with_and(self):
        text = (
            "Corridor\n"
            "You can see two exits: north and south.\n"
        )
        result = parse_room(text)
        assert result is not None
        _, exits, _ = result
        assert exits == ["north", "south"]

    def test_exits_case_insensitive(self):
        text = (
            "Room\n"
            "you can see these exits: North, South.\n"
        )
        result = parse_room(text)
        assert result is not None

    def test_three_exits_with_and(self):
        text = (
            "Junction\n"
            "You can see three exits: north, east, and west.\n"
        )
        result = parse_room(text)
        assert result is not None
        _, exits, _ = result
        assert exits == ["north", "east", "west"]

    def test_no_exits_line_returns_none(self):
        text = "Some random text\nwith no exit info\n"
        assert parse_room(text) is None

    def test_room_name_is_first_non_indented_line(self):
        text = (
            "The Grand Hall\n"
            "   An ornate chamber with gilded columns.\n"
            "   Portraits line the walls.\n"
            "You can see these exits: north, south, and east.\n"
        )
        result = parse_room(text)
        assert result is not None
        name, _, description = result
        assert name == "The Grand Hall"
        assert "ornate chamber" in description and "Portraits line" in description

    def test_empty_text_returns_none(self):
        assert parse_room("") is None

    def test_only_exits_no_room_name(self):
        text = "   \n   \n   You can see one exit: north.\n"
        # All lines before exits are indented/empty, so no room name
        assert parse_room(text) is None


# ── _command_to_direction ────────────────────────────────────────────


class TestCommandToDirection:
    @pytest.mark.parametrize("cmd,expected", [
        ("N", "north"),
        ("S", "south"),
        ("E", "east"),
        ("W", "west"),
        ("NE", "northeast"),
        ("NW", "northwest"),
        ("SE", "southeast"),
        ("SW", "southwest"),
        ("U", "up"),
        ("UP", "up"),
        ("D", "down"),
        ("DOWN", "down"),
        ("IN", "in"),
        ("OUT", "out"),
        ("O", "out"),
    ])
    def test_known_commands(self, cmd, expected):
        assert _command_to_direction(cmd) == expected

    def test_lowercase_input(self):
        assert _command_to_direction("n") == "north"

    def test_with_whitespace(self):
        assert _command_to_direction("  N  ") == "north"

    def test_non_movement_command(self):
        assert _command_to_direction("LOOK") is None

    def test_empty_string(self):
        assert _command_to_direction("") is None

    def test_buy_command(self):
        assert _command_to_direction("BUY FUEL") is None


# ── DIRECTION_INVERSE completeness ───────────────────────────────────


class TestDirectionInverse:
    def test_all_directions_have_inverse(self):
        """Every canonical direction should have an inverse mapping."""
        all_directions = set(COMMAND_TO_DIRECTION.values())
        for d in all_directions:
            assert d in DIRECTION_INVERSE, f"Missing inverse for '{d}'"

    def test_inverse_is_symmetric(self):
        """If A's inverse is B, then B's inverse should be A."""
        for d, inv in DIRECTION_INVERSE.items():
            assert DIRECTION_INVERSE[inv] == d, (
                f"Asymmetric inverse: {d} -> {inv} but {inv} -> {DIRECTION_INVERSE.get(inv)}"
            )


# ── LocationDB ───────────────────────────────────────────────────────


class TestLocationDB:
    @pytest.fixture
    def db(self, tmp_db):
        db = LocationDB(tmp_db)
        yield db
        db.close()

    def test_schema_creation(self, db):
        """Tables should exist after initialization."""
        conn = db._conn
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        table_names = {r["name"] for r in tables}
        assert "rooms" in table_names
        assert "edges" in table_names
        assert "room_entities" in table_names

    def test_upsert_room_insert(self, db):
        room_id = db.upsert_room(
            "Landing Pad",
            "Earth",
            "Sol",
            description="A flat expanse of reinforite.",
            exits=["north", "out"],
        )
        assert isinstance(room_id, int)
        row = db.get_room("Landing Pad", "Earth", "Sol")
        assert row is not None
        assert row["name"] == "Landing Pad"
        assert row["description"] == "A flat expanse of reinforite."
        assert row["visit_count"] == 1
        exits = json.loads(row["exits"])
        assert exits == ["north", "out"]

    def test_upsert_room_update_increments_visit(self, db):
        db.upsert_room("Room A", "Earth", "Sol")
        db.upsert_room("Room A", "Earth", "Sol")
        row = db.get_room("Room A", "Earth", "Sol")
        assert row["visit_count"] == 2

    def test_upsert_room_preserves_exits_on_null_update(self, db):
        db.upsert_room("Room A", "Earth", "Sol", exits=["north"])
        db.upsert_room("Room A", "Earth", "Sol")  # exits=None
        row = db.get_room("Room A", "Earth", "Sol")
        exits = json.loads(row["exits"])
        assert exits == ["north"]

    def test_upsert_room_updates_exits_when_provided(self, db):
        db.upsert_room("Room A", "Earth", "Sol", exits=["north"])
        db.upsert_room("Room A", "Earth", "Sol", exits=["north", "south"])
        row = db.get_room("Room A", "Earth", "Sol")
        exits = json.loads(row["exits"])
        assert exits == ["north", "south"]

    def test_upsert_room_different_planets_are_separate(self, db):
        id1 = db.upsert_room("Landing Pad", "Earth", "Sol")
        id2 = db.upsert_room("Landing Pad", "Mars", "Sol")
        assert id1 != id2

    def test_get_room_nonexistent(self, db):
        assert db.get_room("Nowhere", "Earth", "Sol") is None

    def test_get_room_by_id(self, db):
        room_id = db.upsert_room("Test Room", "Earth", "Sol")
        row = db.get_room_by_id(room_id)
        assert row is not None
        assert row["name"] == "Test Room"

    def test_get_room_by_id_nonexistent(self, db):
        assert db.get_room_by_id(9999) is None

    def test_add_edge_and_get_neighbors(self, db):
        id1 = db.upsert_room("Room A", "Earth", "Sol")
        id2 = db.upsert_room("Room B", "Earth", "Sol")
        db.add_edge(id1, "north", id2)
        neighbors = db.get_neighbors(id1)
        assert neighbors == {"north": "Room B"}

    def test_add_edge_duplicate_ignored(self, db):
        id1 = db.upsert_room("Room A", "Earth", "Sol")
        id2 = db.upsert_room("Room B", "Earth", "Sol")
        db.add_edge(id1, "north", id2)
        db.add_edge(id1, "north", id2)  # duplicate
        neighbors = db.get_neighbors(id1)
        assert len(neighbors) == 1

    def test_remove_edge(self, db):
        id1 = db.upsert_room("Room A", "Earth", "Sol")
        id2 = db.upsert_room("Room B", "Earth", "Sol")
        db.add_edge(id1, "north", id2)
        assert db.get_neighbors(id1) == {"north": "Room B"}
        db.remove_edge(id1, "north")
        assert db.get_neighbors(id1) == {}

    def test_multiple_edges(self, db):
        id1 = db.upsert_room("Center", "Earth", "Sol")
        id2 = db.upsert_room("North Room", "Earth", "Sol")
        id3 = db.upsert_room("South Room", "Earth", "Sol")
        db.add_edge(id1, "north", id2)
        db.add_edge(id1, "south", id3)
        neighbors = db.get_neighbors(id1)
        assert neighbors == {"north": "North Room", "south": "South Room"}

    def test_get_neighbors_with_visits(self, db):
        id1 = db.upsert_room("Center", "Earth", "Sol")
        id2 = db.upsert_room("North Room", "Earth", "Sol")
        db.upsert_room("North Room", "Earth", "Sol")  # visit again
        db.add_edge(id1, "north", id2)
        result = db.get_neighbors_with_visits(id1)
        assert "north" in result
        assert result["north"] == ("North Room", 2)

    def test_get_visit_count(self, db):
        room_id = db.upsert_room("Room", "Earth", "Sol")
        assert db.get_visit_count(room_id) == 1
        db.upsert_room("Room", "Earth", "Sol")
        assert db.get_visit_count(room_id) == 2

    def test_get_visit_count_nonexistent(self, db):
        assert db.get_visit_count(9999) == 0

    def test_timestamps_are_set(self, db):
        db.upsert_room("Room", "Earth", "Sol")
        row = db.get_room("Room", "Earth", "Sol")
        assert row["first_visited"] is not None
        assert row["last_visited"] is not None
        assert row["first_visited"] > 0

    def test_upsert_room_entities_and_get(self, db):
        room_id = db.upsert_room("Office", "Earth", "Sol")
        entities = [
            ("the manager", "npc"),
            ("a police box", "object"),
        ]
        db.upsert_room_entities(room_id, entities)
        got = db.get_room_entities(room_id)
        assert set(got) == {("the manager", "npc"), ("a police box", "object")}

    def test_upsert_room_entities_updates_last_seen(self, db):
        import time
        room_id = db.upsert_room("Office", "Earth", "Sol")
        db.upsert_room_entities(room_id, [("the manager", "npc")])
        t1 = db._conn.execute(
            "SELECT last_seen FROM room_entities WHERE room_id = ?", (room_id,)
        ).fetchone()[0]
        time.sleep(0.01)
        db.upsert_room_entities(room_id, [("the manager", "npc")])
        t2 = db._conn.execute(
            "SELECT last_seen FROM room_entities WHERE room_id = ?", (room_id,)
        ).fetchone()[0]
        assert t2 >= t1

    def test_get_room_entities_empty(self, db):
        room_id = db.upsert_room("Empty Room", "Earth", "Sol")
        assert db.get_room_entities(room_id) == []


# ── parse_room_entities ────────────────────────────────────────────


class TestParseRoomEntities:
    def test_parses_you_can_see_the(self):
        text = (
            "Office\n"
            "   A small office.\n"
            "You can see these exits: north.\n"
            "You can see the manager.\n"
        )
        entities = parse_room_entities(text)
        assert entities == [("the manager", "npc")]

    def test_parses_you_can_see_a(self):
        text = (
            "Street\n"
            "You can see one exit: east.\n"
            "You can see a police box.\n"
        )
        entities = parse_room_entities(text)
        assert entities == [("a police box", "object")]

    def test_ignores_other_players_is_here(self):
        text = (
            "Concourse\n"
            "You can see these exits: north, south.\n"
            "Cypher is here.\n"
            "You can see the manager.\n"
        )
        entities = parse_room_entities(text)
        assert entities == [("the manager", "npc")]

    def test_returns_empty_without_exits_line(self):
        assert parse_room_entities("No exits here.\n") == []

    def test_stops_at_blank_line(self):
        text = (
            "Room\n"
            "You can see one exit: north.\n"
            "You can see a signpost.\n"
            "\n"
            "Some other text.\n"
        )
        entities = parse_room_entities(text)
        assert entities == [("a signpost", "object")]

    def test_classifies_npc_vs_object(self):
        text_npc = (
            "Room\nYou can see one exit: north.\nYou can see a bureaucrat.\n"
        )
        text_obj = (
            "Room\nYou can see one exit: north.\nYou can see a vending machine.\n"
        )
        assert parse_room_entities(text_npc) == [("a bureaucrat", "npc")]
        assert parse_room_entities(text_obj) == [("a vending machine", "object")]


# ── LocationTracker ──────────────────────────────────────────────────


class TestLocationTracker:
    @pytest.fixture
    def tracker(self, tmp_db):
        return LocationTracker(db_path=tmp_db)

    def test_initial_state(self, tracker):
        assert tracker.current is None
        assert tracker._current_planet == "Earth"
        assert tracker._current_system == "Sol"
        assert not tracker.is_stuck

    def test_update_with_room(self, tracker, game_room_text):
        changed = tracker.update(game_room_text)
        # First room seen, no previous — returns False (prev_name is None)
        assert changed is False
        assert tracker.current is not None
        assert tracker.current.name == "Landing Pad"
        assert tracker.current.exits == ["north", "out"]
        assert tracker.current.planet == "Earth"
        assert tracker.current.system == "Sol"

    def test_update_stores_room_entities(self, tracker):
        text = (
            "Office\n"
            "   A small office.\n"
            "You can see these exits: north.\n"
            "You can see the manager.\n"
            "You can see a police box.\n"
        )
        tracker.update(text)
        assert tracker.current is not None
        entities = tracker._db.get_room_entities(tracker.current.room_id)
        assert set(entities) == {("the manager", "npc"), ("a police box", "object")}

    def test_update_ignores_other_players_in_entities(self, tracker):
        text = (
            "Concourse\n"
            "You can see one exit: north.\n"
            "Cypher is here.\n"
            "You can see a signpost.\n"
        )
        tracker.update(text)
        entities = tracker._db.get_room_entities(tracker.current.room_id)
        assert entities == [("a signpost", "object")]

    def test_update_returns_true_on_room_change(self, tracker):
        text1 = "Room A\nYou can see one exit: north.\n"
        text2 = "Room B\nYou can see one exit: south.\n"
        tracker.update(text1)
        changed = tracker.update(text2, last_command="N")
        assert changed is True
        assert tracker.current.name == "Room B"

    def test_update_returns_false_on_same_room(self, tracker):
        text = "Room A\nYou can see one exit: north.\n"
        tracker.update(text)
        changed = tracker.update(text)
        assert changed is False

    def test_update_records_edges(self, tracker):
        text1 = "Room A\nYou can see one exit: north.\n"
        text2 = "Room B\nYou can see one exit: south.\n"
        tracker.update(text1)
        tracker.update(text2, last_command="N")
        # Room A should have north -> Room B
        assert tracker.current.name == "Room B"
        # Check DB has the edge
        room_a = tracker._db.get_room("Room A", "Earth", "Sol")
        neighbors = tracker._db.get_neighbors(room_a["id"])
        assert "north" in neighbors
        assert neighbors["north"] == "Room B"

    def test_update_records_inverse_edge(self, tracker):
        text1 = "Room A\nYou can see one exit: north.\n"
        text2 = "Room B\nYou can see one exit: south.\n"
        tracker.update(text1)
        tracker.update(text2, last_command="N")
        # Room B should have south -> Room A (inverse edge)
        room_b = tracker._db.get_room("Room B", "Earth", "Sol")
        neighbors = tracker._db.get_neighbors(room_b["id"])
        assert "south" in neighbors
        assert neighbors["south"] == "Room A"

    def test_update_no_edge_without_movement_command(self, tracker):
        text1 = "Room A\nYou can see one exit: north.\n"
        text2 = "Room B\nYou can see one exit: south.\n"
        tracker.update(text1)
        tracker.update(text2, last_command="LOOK")
        room_a = tracker._db.get_room("Room A", "Earth", "Sol")
        neighbors = tracker._db.get_neighbors(room_a["id"])
        assert len(neighbors) == 0

    def test_update_with_no_room_description(self, tracker):
        text = "You pick up the shiny coin.\n"
        changed = tracker.update(text)
        assert changed is False
        assert tracker.current is None

    def test_update_planet(self, tracker):
        tracker.update_planet("Mars", "Sol")
        assert tracker._current_planet == "Mars"
        assert tracker._current_system == "Sol"

    def test_visit_count_increments(self, tracker):
        text = "Room A\nYou can see one exit: north.\n"
        tracker.update(text)
        assert tracker.current.visit_count == 1
        tracker.update(text)
        assert tracker.current.visit_count == 2

    def test_recent_path_tracking(self, tracker):
        rooms = [
            f"Room {chr(65+i)}\nYou can see one exit: north.\n"
            for i in range(4)
        ]
        for i, text in enumerate(rooms):
            cmd = "N" if i > 0 else ""
            tracker.update(text, last_command=cmd)
        assert len(tracker._recent_path) == 3
        assert tracker._recent_path == ["Room A", "Room B", "Room C"]

    def test_recent_path_limited_to_5(self, tracker):
        rooms = [
            f"Room {chr(65+i)}\nYou can see one exit: north.\n"
            for i in range(8)
        ]
        for i, text in enumerate(rooms):
            cmd = "N" if i > 0 else ""
            tracker.update(text, last_command=cmd)
        assert len(tracker._recent_path) == 5


# ── note_failure and is_stuck ────────────────────────────────────────


class TestLocationTrackerFailure:
    @pytest.fixture
    def tracker(self, tmp_db):
        return LocationTracker(db_path=tmp_db)

    def test_note_failure_on_cant_move(self, tracker):
        tracker.note_failure("You can't move in that direction.", "N")
        assert len(tracker._failed_commands) == 1

    def test_note_failure_on_dont_understand(self, tracker):
        tracker.note_failure("I don't understand that command.", "XYZZY")
        assert len(tracker._failed_commands) == 1

    def test_note_failure_on_cannot_go(self, tracker):
        tracker.note_failure("You cannot go that way.", "W")
        assert len(tracker._failed_commands) == 1

    def test_note_failure_ignores_normal_text(self, tracker):
        tracker.note_failure("You pick up the coin.", "GET COIN")
        assert len(tracker._failed_commands) == 0

    def test_is_stuck_after_three_failures(self, tracker):
        assert not tracker.is_stuck
        tracker.note_failure("can't move", "N")
        tracker.note_failure("can't move", "E")
        tracker.note_failure("can't move", "W")
        assert tracker.is_stuck

    def test_failures_cleared_on_room_change(self, tracker):
        text1 = "Room A\nYou can see one exit: north.\n"
        text2 = "Room B\nYou can see one exit: south.\n"
        tracker.update(text1)
        tracker.note_failure("can't move", "E")
        tracker.note_failure("can't move", "W")
        tracker.note_failure("can't move", "S")
        assert tracker.is_stuck
        tracker.update(text2, last_command="N")
        assert not tracker.is_stuck

    def test_failed_commands_stored_uppercase(self, tracker):
        tracker.note_failure("can't move", "n")
        assert tracker._failed_commands[0] == "N"

    def test_record_movement_blocked_removes_edge_and_records_failure(self, tracker):
        text1 = "Room A\nYou can see one exit: north.\n"
        text2 = "Room B\nYou can see one exit: south.\n"
        tracker.update(text1)
        tracker.update(text2, last_command="N")
        assert tracker.current and tracker.current.name == "Room B"
        neighbors_before = tracker._db.get_neighbors(tracker.current.room_id)
        assert "south" in neighbors_before
        tracker.record_movement_blocked("S")
        assert len(tracker._failed_commands) == 1
        assert tracker._failed_commands[0] == "S"
        neighbors_after = tracker._db.get_neighbors(tracker.current.room_id)
        assert "south" not in neighbors_after


# ── LocationTracker.status_text ──────────────────────────────────────


class TestLocationStatusText:
    @pytest.fixture
    def tracker(self, tmp_db):
        return LocationTracker(db_path=tmp_db)

    def test_status_text_unknown_location(self, tracker):
        text = tracker.status_text()
        assert "unknown" in text.lower()

    def test_status_text_with_room(self, tracker, game_room_text):
        tracker.update(game_room_text)
        text = tracker.status_text()
        assert "Landing Pad" in text
        assert "north" in text
        assert "out" in text

    def test_status_text_shows_exits(self, tracker, game_room_text_multi_exits):
        tracker.update(game_room_text_multi_exits)
        text = tracker.status_text()
        assert "AVAILABLE EXITS" in text
        assert "north" in text
        assert "east" in text
        assert "south" in text
        assert "west" in text

    def test_status_text_shows_known_destinations(self, tracker):
        text1 = "Room A\nYou can see one exit: north.\n"
        text2 = "Room B\nYou can see one exit: south.\n"
        tracker.update(text1)
        tracker.update(text2, last_command="N")
        # Go back to Room A
        tracker.update(text1, last_command="S")
        text = tracker.status_text()
        assert "KNOWN DESTINATIONS" in text
        assert "Room B" in text

    def test_status_text_shows_unexplored(self, tracker):
        text = (
            "Room A\n"
            "You can see these exits: north, south, and east.\n"
        )
        tracker.update(text)
        status = tracker.status_text()
        assert "UNEXPLORED" in status

    def test_status_text_shows_recent_path(self, tracker):
        rooms = [
            f"Room {chr(65+i)}\nYou can see one exit: north.\n"
            for i in range(3)
        ]
        for i, text in enumerate(rooms):
            cmd = "N" if i > 0 else ""
            tracker.update(text, last_command=cmd)
        status = tracker.status_text()
        assert "RECENT PATH" in status
        assert "Room A" in status
        assert "Room B" in status

    def test_status_text_shows_stuck_warning(self, tracker):
        text = "Room A\nYou can see one exit: north.\n"
        tracker.update(text)
        tracker.note_failure("can't move", "E")
        tracker.note_failure("can't move", "W")
        tracker.note_failure("can't move", "S")
        status = tracker.status_text()
        assert "WARNING" in status
        assert "FAILING" in status


# ── EXITS_RE regex ───────────────────────────────────────────────────


class TestExitsRegex:
    @pytest.mark.parametrize("line,expected_group", [
        ("You can see these exits: north, east, south, and out.", "north, east, south, and out"),
        ("You can see two exits: north and out.", "north and out"),
        ("You can see one exit: north.", "north"),
        ("You can see three exits: east, west, and up.", "east, west, and up"),
    ])
    def test_exits_regex_matches(self, line, expected_group):
        m = EXITS_RE.search(line)
        assert m is not None
        assert m.group(1).rstrip(".").strip() == expected_group

    def test_exits_regex_no_match(self):
        assert EXITS_RE.search("Nothing here.") is None


# ── Location dataclass ───────────────────────────────────────────────


class TestLocationDataclass:
    def test_create_location(self):
        loc = Location(
            name="Test Room",
            planet="Earth",
            system="Sol",
            exits=["north", "south"],
            connections={"north": "Other Room"},
            visit_count=3,
            room_id=1,
        )
        assert loc.name == "Test Room"
        assert loc.planet == "Earth"
        assert loc.system == "Sol"
        assert loc.exits == ["north", "south"]
        assert loc.connections == {"north": "Other Room"}
        assert loc.visit_count == 3
        assert loc.room_id == 1
