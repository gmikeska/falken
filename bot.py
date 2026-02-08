#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "httpx>=0.27",
# ]
# ///
"""
Falken — an AI bot that plays Federation 2 via Ollama.

Connects to the Fed2 game server over TCP, reads text output,
feeds it to a local Ollama model, and sends back the model's
chosen commands.
"""

import argparse
import asyncio
import logging
import os
import re
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import httpx

from config import (
    CONTEXT_LINES,
    FED2_HOST,
    FED2_PORT,
    FED2_PASSWORD,
    FED2_USERNAME,
    MAP_DB_PATH,
    OLLAMA_MODEL,
    OLLAMA_URL,
    READ_SETTLE_DELAY,
)
from objectives import (
    ObjectiveTracker,
    NO_SHIP_OBJECTIVES,
    HAS_SHIP_OBJECTIVES,
)
from location import LocationTracker, _command_to_direction

log = logging.getLogger("falken")

# ── Telnet byte constants ────────────────────────────────────────────
IAC  = bytes([255])
DONT = bytes([254])
DO   = bytes([253])
WONT = bytes([252])
WILL = bytes([251])
SB   = bytes([250])
SE   = bytes([240])

TELNET_COMMANDS = {WILL, WONT, DO, DONT}


# ── Guides ────────────────────────────────────────────────────────────

GUIDES_DIR = Path(__file__).parent / "guides"

def _load_guide(name: str) -> str:
    path = GUIDES_DIR / name
    if path.exists():
        return path.read_text()
    return ""

GUIDE_NO_SHIP = _load_guide("no_ship.md")
GUIDE_HAS_SHIP = _load_guide("has_ship.md")


# ── System prompt ────────────────────────────────────────────────────

SYSTEM_PROMPT_BASE = """\
You are Falken, an AI playing the text-based space trading game Federation 2.

## How the game works
- Federation 2 is a MUD-style game. You type short commands and receive text descriptions.
- You start as a Groundhog on Earth with no ship.
- Progression: Groundhog → Commander → Captain → Adventurer → Merchant → Trader → \
Industrialist → Manufacturer → Financier → Founder → Engineer → Technocrat → \
Gengineer → Magnate → Plutocrat.

## Key commands
- Movement: N, S, E, W, NE, NW, SE, SW, IN, OUT, UP, DOWN
- LOOK — see current room and who's here
- GLANCE — brief room description
- EXAMINE <thing> — examine something/someone
- SCORE — see your stats
- HELP — general help
- HELP <topic> — help on a topic
- WHO — list online players
- COM <message> — talk to everyone in the game
- SAY <message> — talk to people in your room
- BOARD — board your personal shuttle (go to/from ship) — ONLY if you own a ship
- BUY FUEL — buy a full tank of fuel (do it on the ground, cheaper) — ONLY if you own a ship
- WORK — view the job board — ONLY if you own a ship
- AC <number> — accept a job from the board
- COLLECT — pick up cargo at Armstrong Cuthbert office
- BUY <item> — buy something
- BUY INSURANCE — buy life insurance at the hospital
- BRIBE CLERK — bribe the clerk for a ship permit (at the GA HQ licensing office)
- BUY SHIP — buy a ship at Jarrow Shipbuilders
- INVENTORY or INV — see what you're carrying
- BALANCE — check your bank balance
- REPAY <amount> — repay your loan
- STATUS — ship status
- QUIT — leave the game (NEVER use this unless explicitly told to)

## Reference guide for your current phase
{phase_guide}

## Response format
Always respond in EXACTLY this two-line format:
THINK: [your reasoning: where am I, where do I need to go, what to do next]
DO: [single game command]

Example:
THINK: I'm at the Terminus. My objective is the Hospital which is south of the Concourse. I should go east to the Concourse first.
DO: E

## Important rules
- You can ONLY move through exits listed in the room description. Never try unlisted directions.
- If a command fails, STOP trying it and pick a DIFFERENT approach.
- Do NOT wander aimlessly. Move with purpose toward your current objective.
- Do NOT immediately backtrack — if you just went WEST, do not go EAST right away \
unless you have a specific reason.
- Be social: say hello when you enter bars or meet other players.
- If the game asks you a yes/no question, respond with YES or NO.
- If you are stuck or confused, try LOOK.
- NEVER type QUIT.
- NEVER type NEW as a command by itself. Login is handled automatically.
- If a PLAYER INSTRUCTION appears below, it OVERRIDES your current objective. Do what the player asked.

{player_instruction_section}

## YOUR CURRENT LOCATION
{location_status}

## YOUR CURRENT OBJECTIVE — This is your immediate priority.
{objective_status}
"""


CREATION_SYSTEM_PROMPT = """\
You are Falken, helping a user create a new character in Federation 2.

The game server is asking character creation questions. Your job:
1. Read the server's output.
2. Explain to the user what the server is asking, in plain friendly language.
3. Ask the user what they'd like to answer.
4. Keep it brief — one or two sentences max.

Do NOT answer for the user. Do NOT send game commands. Just translate and ask.
If the server is confirming something or showing info (not asking a question), \
say so briefly.
"""


# ── Telnet helpers ───────────────────────────────────────────────────

def strip_telnet(data: bytes) -> bytes:
    """Remove telnet negotiation sequences from raw data."""
    out = bytearray()
    i = 0
    while i < len(data):
        if data[i:i+1] == IAC:
            if i + 1 < len(data):
                cmd = data[i+1:i+2]
                if cmd in TELNET_COMMANDS:
                    i += 3  # IAC + CMD + OPTION
                    continue
                elif cmd == SB:
                    # skip until IAC SE
                    end = data.find(IAC + SE, i)
                    if end == -1:
                        break
                    i = end + 2
                    continue
                elif cmd == IAC:
                    out.append(255)
                    i += 2
                    continue
                else:
                    i += 2
                    continue
            else:
                break
        else:
            out.append(data[i])
            i += 1
    return bytes(out)


def make_telnet_response(data: bytes) -> bytes:
    """Auto-respond to telnet negotiations (refuse everything)."""
    responses = bytearray()
    i = 0
    while i < len(data):
        if data[i:i+1] == IAC and i + 2 < len(data):
            cmd = data[i+1:i+2]
            opt = data[i+2:i+3]
            if cmd == DO:
                responses.extend(IAC + WONT + opt)
            elif cmd == WILL:
                responses.extend(IAC + DONT + opt)
            i += 3
        else:
            i += 1
    return bytes(responses)


# ── ANSI escape stripper ─────────────────────────────────────────────

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


# ── Ollama client ────────────────────────────────────────────────────

async def ask_ollama(
    client: httpx.AsyncClient,
    messages: list[dict],
    model: str = OLLAMA_MODEL,
    num_predict: int = 60,
) -> str:
    """Send a chat completion request to Ollama and return the response."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.4,
            "num_predict": num_predict,
        },
    }
    resp = await client.post(
        f"{OLLAMA_URL}/api/chat",
        json=payload,
        timeout=120.0,
    )
    resp.raise_for_status()
    body = resp.json()
    return body["message"]["content"].strip()


# ── Main bot loop ────────────────────────────────────────────────────

LOGS_DIR = Path(__file__).parent / "logs"

# Obvious phrases that mean movement was blocked (avoids AI call for common cases)
MOVEMENT_BLOCKED_PHRASES = (
    "can't move",
    "cannot go",
    "can't go",
    "blocks your way",
    "blocks the way",
)


class Fed2Bot:
    def __init__(self, username: str, password: str, interactive: bool = False):
        self.username = username
        self.password = password
        self.interactive = interactive
        # When True, we've injected "buy insurance" after detecting wake-at-hospital; clear when leaving hospital
        self._injected_hospital_insurance: bool = False
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.history: deque[str] = deque(maxlen=CONTEXT_LINES)
        self.http: httpx.AsyncClient | None = None
        self._last_recv: float = 0.0
        # Track login state
        self._login_phase = True
        self._sent_username = False
        self._sent_password = False
        # Character creation: when username is 'new', prompt the user
        self._creating_character = self.username.lower() == "new"
        # Game state tracking
        self._has_ship = False
        # Objective trackers (one per phase); skip insurance by default (only buy if we wake at hospital after dying)
        self._no_ship_tracker = ObjectiveTracker(
            NO_SHIP_OBJECTIVES, start_index=1
        )
        self._has_ship_tracker = ObjectiveTracker(HAS_SHIP_OBJECTIVES, loop=True)
        # Location tracking
        self.location = LocationTracker(db_path=MAP_DB_PATH)
        self._last_command: str = ""
        self._pending_instructions: list[str] = []
        self._active_instruction: str | None = None  # shown in system prompt for N turns
        self._instruction_turns_left: int = 0
        # Pathfinding: when set, send these commands one per turn until arrival or failure
        self._nav_path: list[str] = []
        self._nav_target: str | None = None
        self._last_was_nav: bool = False
        self._room_before_nav: str | None = None  # room name when we sent last nav command
        self._pending_nav_to: str | None = None  # after LOOK response, pathfind to this destination
        self.conversation: list[dict] = [self._build_system_message()]
        # Session log
        self._session_log: open | None = None

    def add_instruction(self, text: str) -> None:
        """Queue a user instruction for the next LLM call (e.g. from TUI 'talk to bot' mode).
        If the instruction says to go back to / resume the objective, all instructions are cleared.
        """
        raw = text.strip()
        if not raw:
            return
        lower = raw.lower()
        # "go back to your objective", "resume objective", "forget my instruction", etc.
        resume_phrases = (
            "back to your objective",
            "back to the objective",
            "resume your objective",
            "resume the objective",
            "forget my instruction",
            "ignore my instruction",
            "cancel my instruction",
            "clear instruction",
            "no instruction",
            "follow your objective",
            "stick to your objective",
        )
        if any(p in lower for p in resume_phrases):
            self._pending_instructions.clear()
            self._active_instruction = None
            self._instruction_turns_left = 0
            self._log_event("INSTRUCTION", f"(cleared all) {raw}")
            return
        self._pending_instructions = [raw]  # replace any previous
        self._log_event("INSTRUCTION", raw)

    def _parse_go_to_destination(self, instruction: str) -> str | None:
        """If instruction looks like 'go (back) to (the) X' or 'navigate to X', return X."""
        lower = instruction.strip().lower()
        # "go back to the Terminus", "navigate to Terminus", "go to Hospital"
        for prefix in ("go back to the ", "go back to ", "navigate to the ", "navigate to ", "go to the ", "go to ", "head to the ", "head to ", "travel to the ", "travel to ", "towards the ", "towards "):
            if lower.startswith(prefix):
                place = instruction.strip()[len(prefix):].strip()
                return place if place else None
        return None

    def _maybe_start_nav_from_instruction(self) -> None:
        """If there are pending 'go to X' instructions, promote them and request LOOK for nav start.
        Pathfinding runs after the LOOK response (see _start_nav_after_look).
        """
        if not self._pending_instructions:
            return
        self._active_instruction = "\n".join(self._pending_instructions)
        self._pending_instructions.clear()
        self._instruction_turns_left = 5
        dest = self._parse_go_to_destination(self._active_instruction)
        if dest and self.location.current:
            self._pending_nav_to = dest  # loop will send LOOK; we pathfind after LOOK response

    def _start_nav_after_look(self) -> None:
        """After a LOOK response, run pathfinding from current location and set _nav_path."""
        if not self._pending_nav_to or not self.location.current:
            return
        dest = self._pending_nav_to
        self._pending_nav_to = None
        path = self.location.find_path_to(dest)
        if path:
            self._nav_path = path
            self._nav_target = dest
            log.info("Path to %s (from LOOK): %d steps", dest, len(path))
            self._log_event("NAV", f"Path to {dest}: {len(path)} steps (from LOOK)")
        else:
            log.info("Nav: no path to %s", dest)
            self._log_event("NAV", f"No path to {dest}")

    async def _ask_ai_movement_blocked(self, text: str) -> bool:
        """Ask the LLM whether the game text indicates movement was blocked. Returns True if yes."""
        if not self.http:
            return False
        snippet = text.strip()[:1000]  # limit token use
        prompt = (
            "Does the following game message indicate that the player's movement was blocked, "
            "or that they cannot move in that direction? Reply with only YES or NO.\n\nMessage:\n"
            + snippet
        )
        try:
            response = await ask_ollama(
                self.http,
                [{"role": "user", "content": prompt}],
                num_predict=10,
            )
            return response.strip().upper().startswith("YES")
        except Exception as e:
            log.debug("AI movement-blocked check failed: %s", e)
            return False

    @property
    def objective_tracker(self) -> ObjectiveTracker:
        """Return the active objective tracker for the current phase."""
        return self._has_ship_tracker if self._has_ship else self._no_ship_tracker

    def _build_system_message(self) -> dict:
        """Build the system message with the appropriate phase guide."""
        guide = GUIDE_HAS_SHIP if self._has_ship else GUIDE_NO_SHIP
        objective_status = self.objective_tracker.status_text()
        location_status = self.location.status_text()
        if self._active_instruction:
            player_section = (
                "## PLAYER INSTRUCTION (DO THIS NOW)\n"
                f"{self._active_instruction}\n\n"
                "This overrides your current objective. Follow it until done."
            )
        else:
            player_section = ""
        prompt = SYSTEM_PROMPT_BASE.format(
            phase_guide=guide,
            objective_status=objective_status,
            location_status=location_status,
            player_instruction_section=player_section,
        )
        return {"role": "system", "content": prompt}

    def _check_objectives(self, text: str) -> bool:
        """Check game text for objective completion. Returns True on advance."""
        tracker = self.objective_tracker
        if tracker.check(text):
            self._log_event("OBJECTIVE", f"Completed: {tracker.completed[-1]}")
            # If all no-ship objectives done, switch to has-ship phase
            if not self._has_ship and tracker.all_done:
                log.info("All no-ship objectives done — switching to has-ship phase.")
                self._has_ship = True
            # Rebuild system message with new objective
            self.conversation[0] = self._build_system_message()
            current = self.objective_tracker.current
            if current:
                self._log_event("OBJECTIVE", f"Next: {current.goal}")
            return True
        return False

    def _check_hospital_after_death(self, text: str) -> None:
        """If we're at the hospital and text suggests we just woke up after dying, inject buy-insurance instruction."""
        if self._has_ship:
            return
        if not self.location.current:
            return
        room_lower = self.location.current.name.lower()
        if "hospital" not in room_lower:
            self._injected_hospital_insurance = False
            return
        text_lower = text.lower()
        wake_cues = (
            "wake up",
            "wake ",
            "clone",
            "get-well",
            "get well",
            "recreated",
            "your belongings",
            "surrounded by get-well",
        )
        if not any(cue in text_lower for cue in wake_cues):
            return
        if self._injected_hospital_insurance:
            return
        self.add_instruction(
            "Buy insurance now. You just woke up at the hospital after dying."
        )
        self._injected_hospital_insurance = True
        log.info("At hospital after death: injected buy-insurance instruction.")

    def _detect_ship_state(self, text: str):
        """Scan game output for cues that the player owns a ship."""
        if self._has_ship:
            return  # already detected
        lower = text.lower()
        ship_cues = [
            "you bought a ship",
            "you are now the proud owner",
            "your ship is in orbit",
            "shuttle lifts off",
            "ship's bridge",
            "you board the shuttle",
            "loan of",  # ship loan confirmation
            "rank: commander",
        ]
        if any(cue in lower for cue in ship_cues):
            log.info("Ship detected! Switching to has-ship phase.")
            self._has_ship = True
            # Rebuild the system message with the new guide
            self.conversation[0] = self._build_system_message()

    def _open_session_log(self):
        """Open a timestamped session log file."""
        LOGS_DIR.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = LOGS_DIR / f"session_{ts}.log"
        self._session_log = open(path, "w", encoding="utf-8")
        self._log_event("SESSION", f"Started at {datetime.now().isoformat()}")
        log.info("Session log: %s", path)

    def _log_event(self, tag: str, text: str):
        """Write a tagged line to the session log."""
        if not self._session_log:
            return
        ts = datetime.now().strftime("%H:%M:%S")
        for line in text.splitlines():
            self._session_log.write(f"[{ts}] [{tag}] {line}\n")
        self._session_log.flush()

    async def connect(self):
        log.info("Connecting to %s:%d ...", FED2_HOST, FED2_PORT)
        self.reader, self.writer = await asyncio.open_connection(FED2_HOST, FED2_PORT)
        self.http = httpx.AsyncClient()
        self._open_session_log()
        log.info("Connected.")

    async def disconnect(self):
        if self._session_log:
            self._log_event("SESSION", "Ended")
            self._session_log.close()
            self._session_log = None
        if self.writer:
            self.writer.close()
            await self.writer.wait_closed()
        if self.http:
            await self.http.aclose()

    async def send(self, text: str):
        """Send a line of text to the game server."""
        self._last_command = text
        log.info(">>> %s", text)
        self._log_event("SEND", text)
        self.writer.write((text + "\r\n").encode("utf-8", errors="replace"))
        await self.writer.drain()

    async def read_until_idle(self) -> str:
        """Read data until the server goes quiet for READ_SETTLE_DELAY seconds."""
        chunks: list[bytes] = []
        while True:
            try:
                data = await asyncio.wait_for(
                    self.reader.read(4096),
                    timeout=READ_SETTLE_DELAY,
                )
                if not data:
                    raise ConnectionError("Server closed connection")
                # Respond to telnet negotiations
                neg_resp = make_telnet_response(data)
                if neg_resp:
                    self.writer.write(neg_resp)
                    await self.writer.drain()
                clean = strip_telnet(data)
                chunks.append(clean)
                self._last_recv = time.monotonic()
            except asyncio.TimeoutError:
                break

        raw = b"".join(chunks)
        text = raw.decode("utf-8", errors="replace")
        text = strip_ansi(text)
        if text.strip():
            self._log_event("RECV", text)
        return text

    def _handle_login(self, text: str) -> str | None:
        """Handle automatic login. Returns a command to send, or None."""
        lower = text.lower()
        # Only match the actual "Login:" prompt at the end of the text,
        # not "character name" which appears in the welcome banner.
        if not self._sent_username and "login:" in lower:
            self._sent_username = True
            return self.username
        if self._sent_username and not self._sent_password and "password:" in lower:
            self._sent_password = True
            return self.password
        # Once we've sent both credentials, exit login phase after next output
        if self._sent_password:
            self._login_phase = False
        # If creating a new character, end the login phase after sending 'new'
        # so the character creation handler takes over
        if self._creating_character and self._sent_username:
            self._login_phase = False
        return None

    def _is_creation_finished(self, text: str) -> bool:
        """Detect if character creation is done and the game world has loaded."""
        lower = text.lower()
        # Cues that indicate the player is now in the actual game
        game_started_cues = [
            "obvious exits",
            "you are in",
            "you are on",
            "you are standing",
            "type help",
            "welcome to federation",
            "you can see",
            "armstrong cuthbert",
            "meeting room",
        ]
        return any(cue in lower for cue in game_started_cues)

    async def _prompt_user(self, prompt: str = "> ") -> str:
        """Read a line of input from the user (non-blocking)."""
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: input(prompt)
        )

    async def _handle_creation_step(self, server_text: str) -> str:
        """Use the LLM to explain a creation question, ask the user, return their answer."""
        messages = [
            {"role": "system", "content": CREATION_SYSTEM_PROMPT},
            {"role": "user", "content": f"Here is what the game server just said:\n\n{server_text}"},
        ]
        explanation = await ask_ollama(self.http, messages)
        print(f"\n[Falken]: {explanation}")
        answer = await self._prompt_user("> ")
        return answer.strip()

    @staticmethod
    def _parse_response(response: str) -> tuple[str, str]:
        """Parse THINK/DO format from LLM response.

        Returns (thinking, command).
        """
        thinking = ""
        command = ""
        for line in response.strip().splitlines():
            stripped = line.strip()
            upper = stripped.upper()
            if upper.startswith("THINK:"):
                thinking = stripped[6:].strip()
            elif upper.startswith("DO:"):
                command = stripped[3:].strip()

        # Fallback: if no DO: line, treat first non-THINK line as command
        if not command:
            for line in response.strip().splitlines():
                stripped = line.strip()
                if stripped and not stripped.upper().startswith("THINK:"):
                    command = stripped
                    break

        command = command.strip("`\"'")
        return thinking, command

    async def get_llm_command(self, game_text: str) -> tuple[str, str]:
        """Ask the LLM what command to send given recent game output.

        Returns (thinking, command).
        """
        # Promote any pending instructions so the LLM sees them (and nav may be started)
        self._maybe_start_nav_from_instruction()
        # Refresh system message with current location/objective (and active instruction)
        self.conversation[0] = self._build_system_message()

        # Prepend active instruction to user message too so the LLM definitely sees it
        user_content = game_text
        if self._active_instruction:
            user_content = (
                f"Player instruction (follow this): {self._active_instruction}\n\n"
                "---\n\nLatest game output:\n" + game_text
            )

        # Add game output to conversation
        self.conversation.append({"role": "user", "content": user_content})

        # Keep conversation from growing unbounded:
        # system + last N exchanges
        max_exchanges = 20
        if len(self.conversation) > (1 + max_exchanges * 2):
            self.conversation = (
                [self.conversation[0]]
                + self.conversation[-(max_exchanges * 2):]
            )

        response = await ask_ollama(
            self.http, self.conversation, num_predict=200,
        )
        thinking, command = self._parse_response(response)

        self.conversation.append({"role": "assistant", "content": response})
        self._log_event("THINK", thinking or "(none)")

        # Keep showing the instruction for a few turns, then clear
        if self._instruction_turns_left > 0:
            self._instruction_turns_left -= 1
            if self._instruction_turns_left == 0:
                self._active_instruction = None

        return thinking, command

    async def run(self):
        await self.connect()
        try:
            while True:
                text = await self.read_until_idle()
                if not text.strip():
                    continue

                # Print game output
                for line in text.splitlines():
                    stripped = line.strip()
                    if stripped:
                        self.history.append(stripped)
                print(text, end="", flush=True)

                # Detect game state changes, location, and objective progress
                self._detect_ship_state(text)
                self._check_objectives(text)
                self.location.update(text, self._last_command)
                self._check_hospital_after_death(text)
                if self._last_command:
                    direction = _command_to_direction(self._last_command)
                    if direction:
                        lower = text.lower()
                        blocked = any(p in lower for p in MOVEMENT_BLOCKED_PHRASES) or await self._ask_ai_movement_blocked(text)
                        if blocked:
                            self.location.record_movement_blocked(self._last_command)
                    else:
                        self.location.note_failure(text, self._last_command)

                # Clear nav on arrival, failed move, or when room didn't change (blocked/bounced)
                if self._nav_target and self.location.current:
                    if self.location.current.name.lower() == self._nav_target.lower():
                        self._nav_path = []
                        self._nav_target = None
                        self._room_before_nav = None
                        log.info("Nav: arrived at %s", self.location.current.name)
                        self._log_event("NAV", "Arrived")
                if self._last_was_nav:
                    if self.location.is_stuck:
                        self._nav_path = []
                        self._nav_target = None
                        self._room_before_nav = None
                        log.info("Nav: cleared (move failed)")
                        self._log_event("NAV", "Cleared (move failed)")
                    elif self._room_before_nav and self.location.current and self.location.current.name == self._room_before_nav:
                        self._nav_path = []
                        self._nav_target = None
                        self._room_before_nav = None
                        log.info("Nav: cleared (room unchanged - blocked or invalid path)")
                        self._log_event("NAV", "Cleared (room unchanged)")
                self._last_was_nav = False
                self._room_before_nav = None

                # If we sent LOOK for nav, we now have fresh location; run pathfinding
                self._start_nav_after_look()

                # Promote pending instructions; may set _pending_nav_to (then we send LOOK next)
                self._maybe_start_nav_from_instruction()

                # Send LOOK to get current room before pathfinding
                if self._pending_nav_to:
                    self._log_event("NAV", "LOOK (confirm location)")
                    log.info("Nav: sending LOOK to confirm location before path to %s", self._pending_nav_to)
                    await self.send("LOOK")
                    await asyncio.sleep(0.5)
                    continue

                # Handle login phase automatically
                if self._login_phase and self.username:
                    login_cmd = self._handle_login(text)
                    if login_cmd is not None:
                        # Don't log password
                        if self._sent_password and not self._sent_username:
                            log.info(">>> [password]")
                        await self.send(login_cmd)
                        continue

                # Character creation: LLM explains the question, user answers
                if self._creating_character:
                    if self._is_creation_finished(text):
                        # Creation is done — switch to normal play
                        log.info("Character creation complete, handing off to LLM.")
                        self._creating_character = False
                    else:
                        answer = await self._handle_creation_step(text)
                        await self.send(answer)
                        continue

                # Execute next nav step if we have a path
                if self._nav_path:
                    cmd = self._nav_path.pop(0)
                    self._last_was_nav = True
                    self._room_before_nav = self.location.current.name if self.location.current else None
                    self._log_event("NAV", cmd)
                    log.info("Nav: %s", cmd)
                    print(f"\n[Falken (nav)]: {cmd}")
                    await self.send(cmd)
                    await asyncio.sleep(0.5)
                    continue

                if self.interactive:
                    # In interactive mode, let the user decide
                    # but show what the LLM would suggest
                    context = "\n".join(self.history)
                    thinking, suggestion = await self.get_llm_command(context)
                    if thinking:
                        print(f"\n[Thinking: {thinking}]")
                    print(f"\n[Falken suggests: {suggestion}]")
                    self._log_event("LLM", f"suggests: {suggestion}")
                    user_input = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: input("Your command (Enter to accept suggestion): ")
                    )
                    command = user_input.strip() if user_input.strip() else suggestion
                    if command != suggestion:
                        self._log_event("USER", f"override: {command}")
                else:
                    # Full autopilot
                    context = "\n".join(self.history)
                    thinking, command = await self.get_llm_command(context)
                    if thinking:
                        print(f"\n[Thinking: {thinking}]")
                    print(f"\n[Falken]: {command}")
                    self._log_event("LLM", f"command: {command}")

                await self.send(command)
                # Small delay to avoid hammering
                await asyncio.sleep(0.5)

        except (ConnectionError, EOFError) as e:
            log.error("Connection lost: %s", e)
        except KeyboardInterrupt:
            log.info("Interrupted by user.")
        finally:
            await self.disconnect()


# ── CLI ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Falken — AI bot that plays Federation 2",
    )
    parser.add_argument(
        "-u", "--username",
        default=FED2_USERNAME,
        help="Fed2 character name (or set FED2_USERNAME env var)",
    )
    parser.add_argument(
        "-p", "--password",
        default=FED2_PASSWORD,
        help="Fed2 password (or set FED2_PASSWORD env var)",
    )
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Interactive mode: show LLM suggestion but let you override",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--has-ship",
        action="store_true",
        help="Start in has-ship phase (for existing characters that already own a ship)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    if not args.username:
        print("Error: provide a username via -u or FED2_USERNAME env var.")
        print("  To create a new character, use: -u new")
        sys.exit(1)

    bot = Fed2Bot(
        username=args.username,
        password=args.password,
        interactive=args.interactive,
    )
    if args.has_ship:
        bot._has_ship = True
        bot.conversation[0] = bot._build_system_message()
        log.info("Starting in has-ship phase.")
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
