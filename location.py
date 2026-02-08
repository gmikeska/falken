"""Location tracking for the Falken Fed2 bot.

Parses room descriptions from game output to track the player's
current room, available exits, and known directional connections.
Stores all discovered rooms and edges in a SQLite database.
Detects stuck loops when the same failed commands repeat.
"""

import json
import logging
import re
import sqlite3
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("falken.location")


# Command string (as sent to game) -> canonical direction name
COMMAND_TO_DIRECTION = {
    "N": "north",
    "S": "south",
    "E": "east",
    "W": "west",
    "NE": "northeast",
    "NW": "northwest",
    "SE": "southeast",
    "SW": "southwest",
    "U": "up",
    "UP": "up",
    "D": "down",
    "DOWN": "down",
    "IN": "in",
    "OUT": "out",
    "O": "out",
}

# Direction -> inverse direction (for recording reverse edges)
DIRECTION_INVERSE = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
    "northeast": "southwest",
    "southwest": "northeast",
    "northwest": "southeast",
    "southeast": "northwest",
    "up": "down",
    "down": "up",
    "in": "out",
    "out": "in",
}


@dataclass
class Location:
    """A game location with known connections from the map DB."""

    name: str
    planet: str
    system: str
    exits: list[str]
    connections: dict[str, str]  # direction -> destination room name
    visit_count: int
    room_id: int


# Matches the Fed2 exits line, e.g.:
#   "You can see these exits: north, east, south, and out."
#   "You can see two exits: north and out."
#   "You can see one exit: north."
EXITS_RE = re.compile(
    r"You can see [^:]*exits?:\s*(.+?)\.?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def parse_room(text: str) -> tuple[str, list[str]] | None:
    """Extract room name and exits from game text.

    Returns (name, exits_list) or None if no room description found.
    """
    exits_match = EXITS_RE.search(text)
    if not exits_match:
        return None

    # Parse exits: "north, east, south, and out" → ["north", "east", "south", "out"]
    exits_str = exits_match.group(1)
    exits_str = exits_str.replace(" and ", ", ")
    exits = [e.strip() for e in exits_str.split(",") if e.strip()]

    # Room name: first non-empty, non-indented line before the exits line
    before_exits = text[: exits_match.start()]
    room_name = ""
    for line in before_exits.splitlines():
        stripped = line.strip()
        if stripped and not line.startswith("  ") and not line.startswith("\t"):
            room_name = stripped
            break

    if not room_name:
        return None

    return room_name, exits


def _command_to_direction(command: str) -> str | None:
    """Normalize a movement command to a direction name, or None if not a movement."""
    cmd = command.strip().upper()
    return COMMAND_TO_DIRECTION.get(cmd) or COMMAND_TO_DIRECTION.get(cmd.title())


class LocationDB:
    """Thin SQLite wrapper for rooms and directional edges."""

    def __init__(self, db_path: str | Path):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=True)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS rooms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                planet TEXT NOT NULL DEFAULT 'Earth',
                system TEXT NOT NULL DEFAULT 'Sol',
                description TEXT,
                exits TEXT,
                first_visited REAL,
                last_visited REAL,
                visit_count INTEGER DEFAULT 0,
                UNIQUE(name, planet, system)
            );
            CREATE TABLE IF NOT EXISTS edges (
                from_room_id INTEGER NOT NULL REFERENCES rooms(id),
                direction TEXT NOT NULL,
                to_room_id INTEGER NOT NULL REFERENCES rooms(id),
                PRIMARY KEY(from_room_id, direction)
            );
        """)
        self._conn.commit()

    def upsert_room(
        self,
        name: str,
        planet: str,
        system: str,
        description: str | None = None,
        exits: list[str] | None = None,
    ) -> int:
        now = time.time()
        exits_json = json.dumps(exits) if exits is not None else None
        cur = self._conn.execute(
            """
            INSERT INTO rooms (name, planet, system, description, exits, first_visited, last_visited, visit_count)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(name, planet, system) DO UPDATE SET
                exits = COALESCE(excluded.exits, exits),
                description = COALESCE(excluded.description, description),
                last_visited = excluded.last_visited,
                visit_count = visit_count + 1
            """,
            (name, planet, system, description, exits_json, now, now),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT id FROM rooms WHERE name = ? AND planet = ? AND system = ?",
            (name, planet, system),
        ).fetchone()
        return row["id"]

    def add_edge(self, from_room_id: int, direction: str, to_room_id: int) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO edges (from_room_id, direction, to_room_id) VALUES (?, ?, ?)",
            (from_room_id, direction, to_room_id),
        )
        self._conn.commit()

    def get_room(self, name: str, planet: str, system: str) -> sqlite3.Row | None:
        row = self._conn.execute(
            "SELECT * FROM rooms WHERE name = ? AND planet = ? AND system = ?",
            (name, planet, system),
        ).fetchone()
        return row

    def get_room_by_id(self, room_id: int) -> sqlite3.Row | None:
        row = self._conn.execute("SELECT * FROM rooms WHERE id = ?", (room_id,)).fetchone()
        return row

    def get_neighbors(self, room_id: int) -> dict[str, str]:
        """Return direction -> destination room name for known edges from this room."""
        rows = self._conn.execute(
            """
            SELECT e.direction, r.name
            FROM edges e
            JOIN rooms r ON r.id = e.to_room_id
            WHERE e.from_room_id = ?
            """,
            (room_id,),
        ).fetchall()
        return {row["direction"]: row["name"] for row in rows}

    def get_neighbors_with_visits(self, room_id: int) -> dict[str, tuple[str, int]]:
        """Return direction -> (destination name, destination visit_count) for known edges."""
        rows = self._conn.execute(
            """
            SELECT e.direction, r.name, r.visit_count
            FROM edges e
            JOIN rooms r ON r.id = e.to_room_id
            WHERE e.from_room_id = ?
            """,
            (room_id,),
        ).fetchall()
        return {row["direction"]: (row["name"], row["visit_count"]) for row in rows}

    def get_visit_count(self, room_id: int) -> int:
        row = self._conn.execute(
            "SELECT visit_count FROM rooms WHERE id = ?", (room_id,)
        ).fetchone()
        return row["visit_count"] if row else 0

    def close(self) -> None:
        self._conn.close()


class LocationTracker:
    """Tracks the player's current room and known map; persists to SQLite."""

    RECENT_PATH_LEN = 5

    def __init__(self, db_path: str | Path):
        self._db = LocationDB(db_path)
        self.current: Location | None = None
        self._current_planet = "Earth"
        self._current_system = "Sol"
        self._previous_room_id: int | None = None
        self._recent_path: list[str] = []
        self._failed_commands: deque[str] = deque(maxlen=6)

    def update(self, text: str, last_command: str = "") -> bool:
        """Parse game text for a room description and update location.

        If last_command is a movement and we moved to a new room, records
        directional edges (and inverse) in the DB.

        Returns True if the location changed to a new room.
        """
        result = parse_room(text)
        if result is None:
            return False

        name, exits = result
        prev_room_id = self._previous_room_id
        prev_name = None
        if self.current:
            prev_name = self.current.name

        # Upsert this room
        room_id = self._db.upsert_room(
            name=name,
            planet=self._current_planet,
            system=self._current_system,
            exits=exits,
        )

        # If we moved (different room) and last command was a direction, record edges
        if prev_room_id is not None and prev_room_id != room_id and last_command:
            direction = _command_to_direction(last_command)
            if direction:
                self._db.add_edge(prev_room_id, direction, room_id)
                inv = DIRECTION_INVERSE.get(direction)
                if inv:
                    self._db.add_edge(room_id, inv, prev_room_id)

        # Update recent path
        if self.current and self.current.name != name:
            self._recent_path = (self._recent_path + [self.current.name])[-self.RECENT_PATH_LEN :]
            self._failed_commands.clear()
            log.info("Location: %s (exits: %s)", name, ", ".join(exits))

        self._previous_room_id = room_id

        # Build enriched Location with known connections
        connections = self._db.get_neighbors(room_id)
        visit_count = self._db.get_visit_count(room_id)
        self.current = Location(
            name=name,
            planet=self._current_planet,
            system=self._current_system,
            exits=exits,
            connections=connections,
            visit_count=visit_count,
            room_id=room_id,
        )

        return prev_name is not None and prev_name != name

    def note_failure(self, text: str, command: str) -> None:
        """Record a failed command for loop detection."""
        lower = text.lower()
        if (
            "can't move" in lower
            or "don't understand" in lower
            or "cannot go" in lower
        ):
            self._failed_commands.append(command.strip().upper())

    @property
    def is_stuck(self) -> bool:
        """True if the bot is stuck repeating failed commands."""
        return len(self._failed_commands) >= 3

    def update_planet(self, planet: str, system: str = "Sol") -> None:
        """Update current planet/system (e.g. after BOARD or planet change)."""
        self._current_planet = planet
        self._current_system = system

    def status_text(self) -> str:
        """Return a status block for injection into the LLM system prompt."""
        if not self.current:
            return "Location unknown — type LOOK to orient yourself."

        parts = [
            f"CURRENT ROOM: {self.current.name}",
            f"AVAILABLE EXITS: {', '.join(self.current.exits)}",
        ]

        # Known destinations (with visit count) vs unexplored
        known = []
        unexplored = []
        neighbors_with_visits = self._db.get_neighbors_with_visits(self.current.room_id)
        for d in self.current.exits:
            info = neighbors_with_visits.get(d)
            if info:
                dest_name, dest_visits = info
                known.append(f"  {d} → {dest_name} (visited {dest_visits} times)")
            else:
                unexplored.append(d)
        if known:
            parts.append("KNOWN DESTINATIONS:")
            parts.extend(known)
        if unexplored:
            parts.append(f"UNEXPLORED from here: {', '.join(unexplored)}")

        if self._recent_path:
            trail = self._recent_path + [self.current.name]
            parts.append(f"RECENT PATH: {' → '.join(trail)}")

        if self.is_stuck:
            parts.append(
                "⚠ WARNING: Your recent commands are FAILING. STOP repeating them. "
                "You can ONLY move through the exits listed above. "
                "Try a completely different direction or type LOOK."
            )

        return "\n".join(parts)
