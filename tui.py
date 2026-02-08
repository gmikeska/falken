#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "httpx>=0.27",
#     "textual>=0.70",
# ]
# ///
"""Falken TUI — Textual-based interface for the Federation 2 bot."""

import argparse
import asyncio
import logging
import sys
from datetime import datetime

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import RichLog, Input, Header, Footer, Static

from bot import Fed2Bot, ask_ollama, CREATION_SYSTEM_PROMPT, MOVEMENT_BLOCKED_PHRASES
from config import FED2_HOST, FED2_PORT, FED2_USERNAME, FED2_PASSWORD
from location import _command_to_direction

log = logging.getLogger("falken.tui")


class FalkenApp(App):
    """Textual TUI for the Falken Federation 2 bot."""

    TITLE = "Falken"
    SUB_TITLE = "Federation 2 AI Bot"

    CSS = """
    #main-area {
        height: 1fr;
    }
    #output {
        width: 2fr;
        border: solid $accent;
    }
    #side-panels {
        width: 1fr;
    }
    #objectives-panel {
        height: 1fr;
        border: solid $accent;
        padding: 0 1;
        overflow-y: auto;
    }
    #cogitation {
        height: 2fr;
        border: solid $accent;
    }
    #status-bar {
        height: 1;
        background: $boost;
        color: $text-muted;
        padding: 0 1;
    }
    #cmd {
        dock: bottom;
    }
    """

    BINDINGS = [
        Binding("f2", "toggle_autopilot", "Autopilot", show=True),
        Binding("f3", "toggle_input_mode", "Input→Game/Bot", show=True),
    ]

    def __init__(self, username: str, password: str, has_ship: bool = False):
        super().__init__()
        self._username = username
        self._password = password
        self._has_ship = has_ship
        self.autopilot = True
        self._input_to_bot = False  # False = send to game, True = send to bot as instruction
        self._input_queue: asyncio.Queue[str] = asyncio.Queue()
        self._pending_suggestion: str | None = None
        self.bot: Fed2Bot | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main-area"):
            yield RichLog(id="output", wrap=True, auto_scroll=True)
            with Vertical(id="side-panels"):
                yield Static("Loading...", id="objectives-panel")
                yield RichLog(id="cogitation", wrap=True, auto_scroll=True)
        yield Static("", id="status-bar")
        yield Input(id="cmd", placeholder="Connecting...")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#output", RichLog).border_title = "Game"
        self.query_one("#objectives-panel", Static).border_title = "🎯 Objective"
        self.query_one("#cogitation", RichLog).border_title = "🧠 Cogitation"
        self.query_one("#cmd", Input).focus()
        self._refresh_status()
        self._refresh_input_placeholder()
        self.run_worker(self._bot_loop(), exclusive=True, thread=False)

    # ── Status bar ────────────────────────────────────────────────────

    def _refresh_status(self) -> None:
        bar = self.query_one("#status-bar", Static)
        mode = "AUTO" if self.autopilot else "INTERACTIVE"
        inp = "Bot" if self._input_to_bot else "Game"
        ship = "🚀 Ship" if self.bot and self.bot._has_ship else "🌍 Groundhog"
        if self.bot and self.bot.writer:
            conn = "● Connected"
        else:
            conn = "○ Disconnected"
        room = ""
        if self.bot and self.bot.location.current:
            room = f"  │  📍 {self.bot.location.current.name}"
        bar.update(f" {conn}  │  {mode}  │  Input→{inp}  │  {ship}{room}")

    def _refresh_input_placeholder(self) -> None:
        inp = self.query_one("#cmd", Input)
        if self._input_to_bot:
            inp.placeholder = "Type instruction (sends to bot; F3 = switch to game)"
        else:
            inp.placeholder = (
                "Type command (sends to game; F3 = switch to bot)"
                if not self.bot or self.autopilot
                else "Enter=accept suggestion │ type to override (F3 = switch to bot)"
            )

    # ── Side panel helpers ────────────────────────────────────────────

    def _refresh_objectives(self) -> None:
        panel = self.query_one("#objectives-panel", Static)
        if not self.bot:
            panel.update("Connecting...")
            return
        tracker = self.bot.objective_tracker
        obj = tracker.current
        if obj:
            done = ", ".join(tracker.completed) if tracker.completed else "none"
            panel.update(
                f"[bold]{obj.goal}[/bold]\n"
                f"{obj.hints}\n"
                f"[dim]Step {tracker.current_index + 1}"
                f"/{len(tracker.objectives)} • Done: {done}[/dim]"
            )
        else:
            panel.update("[bold green]All objectives complete![/bold green]")

    def _show_thinking(self, thinking: str, command: str) -> None:
        cog = self.query_one("#cogitation", RichLog)
        ts = datetime.now().strftime("%H:%M:%S")
        if thinking:
            cog.write(Text(f"[{ts}] {thinking}"))
        cog.write(Text(f"→ {command}", style="bold cyan"))

    # ── Output helpers ────────────────────────────────────────────────

    def _game(self, text: str) -> None:
        """Write game server text (no markup interpretation)."""
        out = self.query_one("#output", RichLog)
        for line in text.splitlines():
            if line.strip():
                out.write(Text(line))

    def _falken(self, msg: str) -> None:
        """Write a Falken message in cyan."""
        out = self.query_one("#output", RichLog)
        out.write(Text(msg, style="bold cyan"))

    def _system(self, msg: str) -> None:
        """Write a system message in dim."""
        out = self.query_one("#output", RichLog)
        out.write(Text(msg, style="dim italic"))

    def _error(self, msg: str) -> None:
        """Write an error in red."""
        out = self.query_one("#output", RichLog)
        out.write(Text(msg, style="bold red"))

    def _sent(self, msg: str) -> None:
        """Write a user-sent command in yellow."""
        out = self.query_one("#output", RichLog)
        out.write(Text(f"> {msg}", style="yellow"))

    # ── Bot loop ──────────────────────────────────────────────────────

    async def _bot_loop(self) -> None:
        self.bot = Fed2Bot(
            username=self._username,
            password=self._password,
            interactive=False,
        )
        if self._has_ship:
            self.bot._has_ship = True
            self.bot.conversation[0] = self.bot._build_system_message()

        try:
            await self.bot.connect()
        except Exception as e:
            self._error(f"Connection failed: {e}")
            return

        self._system(f"Connected to {FED2_HOST}:{FED2_PORT}")
        self._refresh_status()
        self._refresh_input_placeholder()
        self._refresh_objectives()

        try:
            while True:
                text = await self.bot.read_until_idle()
                if not text.strip():
                    continue

                # Track history
                for line in text.splitlines():
                    stripped = line.strip()
                    if stripped:
                        self.bot.history.append(stripped)

                # Display game output
                self._game(text)

                # Detect game state changes, location, and objectives
                old_ship = self.bot._has_ship
                self.bot._detect_ship_state(text)

                if self.bot._check_objectives(text):
                    current = self.bot.objective_tracker.current
                    if current:
                        self._system(f"Objective complete! Next: {current.goal}")
                    else:
                        self._system("All objectives for this phase complete!")
                    self._refresh_objectives()

                if self.bot._has_ship != old_ship:
                    self._refresh_status()
                    self._refresh_objectives()
                    self._system("Ship detected! Switching to has-ship phase.")

                # Update location
                if self.bot.location.update(text, self.bot._last_command):
                    self._refresh_status()
                self.bot._check_hospital_after_death(text)
                if self.bot._last_command:
                    direction = _command_to_direction(self.bot._last_command)
                    if direction:
                        lower = text.lower()
                        blocked = any(p in lower for p in MOVEMENT_BLOCKED_PHRASES) or await self.bot._ask_ai_movement_blocked(text)
                        if blocked:
                            self.bot.location.record_movement_blocked(self.bot._last_command)
                    else:
                        self.bot.location.note_failure(text, self.bot._last_command)

                # Clear nav on arrival, failed move, or when room didn't change (blocked/bounced)
                if self.bot._nav_target and self.bot.location.current:
                    if self.bot.location.current.name.lower() == self.bot._nav_target.lower():
                        self.bot._nav_path = []
                        self.bot._nav_target = None
                        self.bot._room_before_nav = None
                        self._system("Nav: arrived.")
                if self.bot._last_was_nav:
                    if self.bot.location.is_stuck:
                        self.bot._nav_path = []
                        self.bot._nav_target = None
                        self.bot._room_before_nav = None
                        self._system("Nav: cleared (move failed).")
                    elif self.bot._room_before_nav and self.bot.location.current and self.bot.location.current.name == self.bot._room_before_nav:
                        self.bot._nav_path = []
                        self.bot._nav_target = None
                        self.bot._room_before_nav = None
                        self._system("Nav: cleared (room unchanged).")
                self.bot._last_was_nav = False
                self.bot._room_before_nav = None

                # If we sent LOOK for nav, we now have fresh location; run pathfinding
                self.bot._start_nav_after_look()

                # Promote pending instructions; may set _pending_nav_to (then we send LOOK next)
                self.bot._maybe_start_nav_from_instruction()

                # Send LOOK to get current room before pathfinding
                if self.bot._pending_nav_to:
                    self.bot._log_event("NAV", "LOOK (confirm location)")
                    self._system("Nav: LOOK to confirm location...")
                    await self.bot.send("LOOK")
                    await asyncio.sleep(0.5)
                    continue

                # ── Login (automatic) ─────────────────────────────────
                if self.bot._login_phase and self.bot.username:
                    login_cmd = self.bot._handle_login(text)
                    if login_cmd is not None:
                        await self.bot.send(login_cmd)
                        continue

                # ── Character creation (always needs user) ────────────
                if self.bot._creating_character:
                    if self.bot._is_creation_finished(text):
                        self._system(
                            "Character creation complete — handing off to AI."
                        )
                        self.bot._creating_character = False
                    else:
                        answer = await self._creation_step(text)
                        await self.bot.send(answer)
                        continue

                # ── Execute next nav step if we have a path ──────────
                if self.bot._nav_path:
                    cmd = self.bot._nav_path.pop(0)
                    self.bot._last_was_nav = True
                    self.bot._room_before_nav = self.bot.location.current.name if self.bot.location.current else None
                    self.bot._log_event("NAV", cmd)
                    self._falken(f"[Falken (nav)]: {cmd}")
                    await self.bot.send(cmd)
                    await asyncio.sleep(0.5)
                    continue

                # ── Normal play ───────────────────────────────────────
                context = "\n".join(self.bot.history)
                thinking, command = await self.bot.get_llm_command(context)
                self._show_thinking(thinking, command)

                if self.autopilot:
                    self._falken(f"[Falken]: {command}")
                    self.bot._log_event("LLM", f"command: {command}")
                    await self.bot.send(command)
                else:
                    # Show suggestion, wait for user
                    self._falken(f"[Falken suggests]: {command}")
                    self.bot._log_event("LLM", f"suggests: {command}")
                    self._pending_suggestion = command
                    if not self._input_to_bot:
                        self.query_one("#cmd", Input).placeholder = (
                            f"Enter=accept '{command}' │ type to override"
                        )
                    else:
                        self._refresh_input_placeholder()

                    user_text = await self._input_queue.get()
                    final = user_text.strip() if user_text.strip() else command
                    if final != command:
                        self.bot._log_event("USER", f"override: {final}")
                        self._sent(final)
                    await self.bot.send(final)

                    self._pending_suggestion = None
                    self._refresh_input_placeholder()

                await asyncio.sleep(0.5)

        except (ConnectionError, EOFError) as e:
            self._error(f"Connection lost: {e}")
        except asyncio.CancelledError:
            pass
        finally:
            await self.bot.disconnect()
            self._system("Disconnected.")
            self._refresh_status()

    async def _creation_step(self, server_text: str) -> str:
        """During creation, ask LLM to explain, then get user input."""
        messages = [
            {"role": "system", "content": CREATION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Here is what the game server just said:\n\n{server_text}"
                ),
            },
        ]
        explanation = await ask_ollama(self.bot.http, messages)
        self._falken(f"[Falken]: {explanation}")
        return await self._input_queue.get()

    # ── Input handling ────────────────────────────────────────────────

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value
        event.input.clear()

        # During creation, always feed input to the queue
        if self.bot and self.bot._creating_character:
            await self._input_queue.put(text)
            return

        if self._input_to_bot:
            # Send to bot as instruction for the next LLM turn (or empty = accept suggestion)
            if text.strip() and self.bot:
                self.bot.add_instruction(text.strip())
                self._system(f"Instruction to bot: {text.strip()!r}")
            elif not self.autopilot:
                # Interactive: empty submit = accept suggestion
                await self._input_queue.put("")
        elif self.autopilot:
            # In autopilot, user can inject commands directly to the game
            if text.strip() and self.bot and self.bot.writer:
                self._sent(text.strip())
                await self.bot.send(text.strip())
        else:
            # Interactive: feed to the queue (empty = accept suggestion)
            await self._input_queue.put(text)

    # ── Actions ───────────────────────────────────────────────────────

    def action_toggle_autopilot(self) -> None:
        self.autopilot = not self.autopilot
        self._refresh_status()
        self._refresh_input_placeholder()
        mode = "AUTOPILOT" if self.autopilot else "INTERACTIVE"
        self._system(f"Switched to {mode} mode.")

        # If switching to autopilot while waiting for input, unblock the
        # bot loop by accepting the current suggestion
        if self.autopilot and self._pending_suggestion is not None:
            self._input_queue.put_nowait("")

    def action_toggle_input_mode(self) -> None:
        self._input_to_bot = not self._input_to_bot
        self._refresh_status()
        self._refresh_input_placeholder()
        dest = "bot (instruction)" if self._input_to_bot else "game (command)"
        self._system(f"Input now sends to: {dest}. Press F3 to toggle.")


# ── CLI ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Falken TUI — Federation 2 AI Bot",
    )
    parser.add_argument(
        "-u", "--username",
        default=FED2_USERNAME,
        help="Character name (or set FED2_USERNAME env var)",
    )
    parser.add_argument(
        "-p", "--password",
        default=FED2_PASSWORD,
        help="Password (or set FED2_PASSWORD env var)",
    )
    parser.add_argument(
        "--has-ship",
        action="store_true",
        help="Start in has-ship phase (existing character with a ship)",
    )
    args = parser.parse_args()

    if not args.username:
        print("Error: provide a username via -u or FED2_USERNAME env var.")
        print("  To create a new character, use: -u new")
        sys.exit(1)

    app = FalkenApp(
        username=args.username,
        password=args.password,
        has_ship=args.has_ship,
    )
    app.run()


if __name__ == "__main__":
    main()
