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

# Canonical direction name -> game command (for pathfinding output)
DIRECTION_TO_COMMAND = {
    "north": "N",
    "south": "S",
    "east": "E",
    "west": "W",
    "northeast": "NE",
    "northwest": "NW",
    "southeast": "SE",
    "southwest": "SW",
    "up": "U",
    "down": "D",
    "in": "IN",
    "out": "OUT",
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


def parse_room(text: str) -> tuple[str, list[str], str] | None:
    """Extract room name, exits, and description from game text.

    Returns (name, exits_list, description) or None if no room description found.
    Description is the text between the room name line and the exits line
    (the indented body paragraphs), stripped of leading/trailing whitespace.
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
    lines = before_exits.splitlines()
    room_name = ""
    name_line_index = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and not line.startswith("  ") and not line.startswith("\t"):
            room_name = stripped
            name_line_index = i
            break

    if not room_name:
        return None

    # Description: everything after the room name line up to the exits line
    description_lines = lines[name_line_index + 1 :]
    description = "\n".join(ln.strip() for ln in description_lines).strip()

    return room_name, exits, description


# Matches "You can see the X." or "You can see a X." (NPCs and objects). Other players use "X is here."
YOU_CAN_SEE_RE = re.compile(
    r"^\s*You can see ((?:the|a|an) .+?)\.\s*$",
    re.IGNORECASE,
)
# Other players: "Cypher is here." — ignore these
IS_HERE_RE = re.compile(r"^\s*.+ is here\.\s*$", re.IGNORECASE)

# Words that suggest an NPC (person/droid) rather than an object
NPC_HINT_WORDS = frozenset(
    {
        "manager", "bureaucrat", "droid", "guard", "clerk", "person", "salesdroid",
        "receptionist", "pilot", "captain", "doctor", "nurse", "assistant", "agent",
        "worker", "vendor", "merchant", "bartender", "waiter", "driver", "guide",
    }
)


def _entity_kind(description: str) -> str:
    """Classify as 'npc' or 'object' from the entity description."""
    lower = description.lower()
    words = set(re.findall(r"\w+", lower))
    if words & NPC_HINT_WORDS:
        return "npc"
    return "object"


def parse_room_entities(text: str) -> list[tuple[str, str]]:
    """Parse NPCs and objects from room text after the exits line. Ignores other players ('X is here.').

    Returns list of (description, kind) with kind in ('npc', 'object').
    Only includes lines like 'You can see the manager.' / 'You can see a police box.'
    """
    exits_match = EXITS_RE.search(text)
    if not exits_match:
        return []

    # Lines after the exits line, until blank line or end (skip leading empty lines)
    after_exits = text[exits_match.end() :]
    lines = after_exits.splitlines()
    entities: list[tuple[str, str]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            # Blank line ends the entity block (or skip leading blanks)
            if entities:
                break
            continue
        if IS_HERE_RE.match(stripped):
            continue  # other player, skip
        see_match = YOU_CAN_SEE_RE.match(stripped)
        if see_match:
            description = see_match.group(1).strip()
            if description:
                kind = _entity_kind(description)
                entities.append((description, kind))
    return entities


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
            CREATE TABLE IF NOT EXISTS room_entities (
                room_id INTEGER NOT NULL REFERENCES rooms(id),
                description TEXT NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('npc', 'object')),
                last_seen REAL NOT NULL,
                PRIMARY KEY(room_id, description)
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

    def remove_edge(self, from_room_id: int, direction: str) -> None:
        """Remove the edge in the given direction from a room (e.g. after 'You can't move')."""
        self._conn.execute(
            "DELETE FROM edges WHERE from_room_id = ? AND direction = ?",
            (from_room_id, direction),
        )
        self._conn.commit()

    def upsert_room_entities(
        self, room_id: int, entities: list[tuple[str, str]]
    ) -> None:
        """Record NPCs and objects seen in a room. entities: list of (description, kind) with kind in ('npc', 'object')."""
        now = time.time()
        for description, kind in entities:
            if not description.strip() or kind not in ("npc", "object"):
                continue
            self._conn.execute(
                """
                INSERT INTO room_entities (room_id, description, kind, last_seen)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(room_id, description) DO UPDATE SET last_seen = excluded.last_seen
                """,
                (room_id, description.strip(), kind, now),
            )
        self._conn.commit()

    def get_room_entities(self, room_id: int) -> list[tuple[str, str]]:
        """Return list of (description, kind) for NPCs and objects in this room."""
        rows = self._conn.execute(
            "SELECT description, kind FROM room_entities WHERE room_id = ? ORDER BY description",
            (room_id,),
        ).fetchall()
        return [(row["description"], row["kind"]) for row in rows]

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

    def find_path(
        self,
        from_room_id: int,
        to_room_name: str,
        planet: str,
        system: str,
    ) -> list[str] | None:
        """BFS from from_room_id to a room whose name matches to_room_name (case-insensitive).
        Returns list of game commands (e.g. ['W', 'N', 'N']) or None if no path.
        Only considers rooms in the same (planet, system). Returns [] if already at target.
        """
        # Room ids in this planet/system
        rows = self._conn.execute(
            "SELECT id, name FROM rooms WHERE planet = ? AND system = ?",
            (planet, system),
        ).fetchall()
        room_ids = {row["id"] for row in rows}
        if from_room_id not in room_ids:
            return None

        # Resolve target room by name (case-insensitive)
        to_lower = to_room_name.lower().strip()
        target_room_id: int | None = None
        target_room_name: str | None = None
        for row in rows:
            if row["name"].lower() == to_lower or to_lower in row["name"].lower():
                target_room_id = row["id"]
                target_room_name = row["name"]
                break
        if target_room_id is None:
            return None
        if from_room_id == target_room_id:
            return []

        # BFS: (room_id, path_so_far) where path_so_far is list of direction names
        visited = {from_room_id}
        queue: deque[tuple[int, list[str]]] = deque([(from_room_id, [])])
        while queue:
            room_id, path = queue.popleft()
            out_edges = self._conn.execute(
                """
                SELECT e.direction, e.to_room_id
                FROM edges e
                JOIN rooms r ON r.id = e.to_room_id
                WHERE e.from_room_id = ? AND r.planet = ? AND r.system = ?
                """,
                (room_id, planet, system),
            ).fetchall()
            for row in out_edges:
                direction, to_id = row["direction"], row["to_room_id"]
                if to_id == target_room_id:
                    # Path is path + [direction]; convert to commands
                    commands = [
                        DIRECTION_TO_COMMAND.get(d, d.upper() if d else "?")
                        for d in path + [direction]
                    ]
                    return commands
                if to_id not in visited and to_id in room_ids:
                    visited.add(to_id)
                    queue.append((to_id, path + [direction]))
        return None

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

        name, exits, description = result
        prev_room_id = self._previous_room_id
        prev_name = None
        if self.current:
            prev_name = self.current.name

        # Upsert this room
        room_id = self._db.upsert_room(
            name=name,
            planet=self._current_planet,
            system=self._current_system,
            description=description or None,
            exits=exits,
        )

        # Record NPCs and objects seen in this room (ignore other players)
        entities = parse_room_entities(text)
        if entities:
            self._db.upsert_room_entities(room_id, entities)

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
        """Record a failed command for loop detection (non-movement failures)."""
        lower = text.lower()
        if (
            "can't move" in lower
            or "don't understand" in lower
            or "cannot go" in lower
            or "blocks your way" in lower
            or "blocks the way" in lower
            or "doesn't like to be disturbed" in lower
            or "pointing you back" in lower
        ):
            self._failed_commands.append(command.strip().upper())

    def record_movement_blocked(self, command: str) -> None:
        """Record that a movement command was blocked: remove edge and add to failed list."""
        direction = _command_to_direction(command)
        if direction and self.current:
            self._db.remove_edge(self.current.room_id, direction)
        self._failed_commands.append(command.strip().upper())

    @property
    def is_stuck(self) -> bool:
        """True if the bot is stuck repeating failed commands."""
        return len(self._failed_commands) >= 3

    def find_path_to(self, room_name: str) -> list[str] | None:
        """Return a list of game commands to reach a room by name, or None if no path."""
        if self.current is None:
            return None
        return self._db.find_path(
            self.current.room_id,
            room_name,
            self._current_planet,
            self._current_system,
        )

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
