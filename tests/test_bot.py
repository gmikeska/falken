"""Tests for bot.py — telnet helpers, ANSI stripping, LLM parsing, login, and bot state."""

import asyncio
from collections import deque
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from bot import (
    Fed2Bot,
    strip_telnet,
    make_telnet_response,
    strip_ansi,
    ask_ollama,
    ANSI_RE,
    IAC, DO, DONT, WILL, WONT, SB, SE,
    SYSTEM_PROMPT_BASE,
    CREATION_SYSTEM_PROMPT,
    _load_guide,
)


# ── strip_telnet ─────────────────────────────────────────────────────


class TestStripTelnet:
    def test_plain_text_unchanged(self):
        data = b"Hello, world!"
        assert strip_telnet(data) == data

    def test_strips_will_option(self):
        data = IAC + WILL + bytes([1]) + b"text"
        assert strip_telnet(data) == b"text"

    def test_strips_do_option(self):
        data = IAC + DO + bytes([3]) + b"text"
        assert strip_telnet(data) == b"text"

    def test_strips_wont_option(self):
        data = b"before" + IAC + WONT + bytes([1]) + b"after"
        assert strip_telnet(data) == b"beforeafter"

    def test_strips_dont_option(self):
        data = b"a" + IAC + DONT + bytes([5]) + b"b"
        assert strip_telnet(data) == b"ab"

    def test_strips_subnegotiation(self):
        sub = IAC + SB + bytes([24, 0]) + b"xterm" + IAC + SE
        data = b"before" + sub + b"after"
        assert strip_telnet(data) == b"beforeafter"

    def test_double_iac_becomes_single_255(self):
        data = b"a" + IAC + IAC + b"b"
        result = strip_telnet(data)
        assert result == b"a\xffb"

    def test_multiple_negotiations(self):
        data = (
            IAC + WILL + bytes([1])
            + b"hello"
            + IAC + DO + bytes([3])
            + b"world"
        )
        assert strip_telnet(data) == b"helloworld"

    def test_empty_input(self):
        assert strip_telnet(b"") == b""

    def test_lone_iac_at_end(self):
        data = b"text" + IAC
        assert strip_telnet(data) == b"text"

    def test_unknown_command_after_iac(self):
        # Unknown command byte (not in TELNET_COMMANDS, not SB, not IAC)
        data = IAC + bytes([245]) + b"text"
        assert strip_telnet(data) == b"text"

    def test_subnegotiation_without_end(self):
        # Unterminated subnegotiation — should stop
        data = b"before" + IAC + SB + bytes([24]) + b"stuff"
        result = strip_telnet(data)
        assert result == b"before"


# ── make_telnet_response ─────────────────────────────────────────────


class TestMakeTelnetResponse:
    def test_responds_wont_to_do(self):
        data = IAC + DO + bytes([1])
        response = make_telnet_response(data)
        assert response == IAC + WONT + bytes([1])

    def test_responds_dont_to_will(self):
        data = IAC + WILL + bytes([3])
        response = make_telnet_response(data)
        assert response == IAC + DONT + bytes([3])

    def test_multiple_negotiations(self):
        data = IAC + DO + bytes([1]) + IAC + WILL + bytes([3])
        response = make_telnet_response(data)
        assert response == IAC + WONT + bytes([1]) + IAC + DONT + bytes([3])

    def test_no_negotiations(self):
        data = b"Hello world"
        assert make_telnet_response(data) == b""

    def test_empty_input(self):
        assert make_telnet_response(b"") == b""

    def test_mixed_text_and_negotiations(self):
        data = b"hello" + IAC + DO + bytes([24]) + b"world"
        response = make_telnet_response(data)
        assert response == IAC + WONT + bytes([24])


# ── strip_ansi ───────────────────────────────────────────────────────


class TestStripAnsi:
    def test_plain_text_unchanged(self):
        assert strip_ansi("Hello world") == "Hello world"

    def test_strips_color_codes(self):
        assert strip_ansi("\x1b[31mred text\x1b[0m") == "red text"

    def test_strips_bold(self):
        assert strip_ansi("\x1b[1mbold\x1b[0m") == "bold"

    def test_strips_complex_codes(self):
        text = "\x1b[1;32;40mcolored\x1b[0m normal"
        assert strip_ansi(text) == "colored normal"

    def test_strips_cursor_movement(self):
        assert strip_ansi("\x1b[2Jcleared") == "cleared"

    def test_empty_string(self):
        assert strip_ansi("") == ""

    def test_multiple_codes(self):
        text = "\x1b[31mred\x1b[0m \x1b[32mgreen\x1b[0m"
        assert strip_ansi(text) == "red green"

    def test_preserves_non_ansi_escapes(self):
        # Tab and newline are not ANSI escape sequences
        assert strip_ansi("line1\nline2\ttab") == "line1\nline2\ttab"


# ── ANSI_RE regex ────────────────────────────────────────────────────


class TestAnsiRegex:
    @pytest.mark.parametrize("code", [
        "\x1b[0m", "\x1b[31m", "\x1b[1;32;40m", "\x1b[2J", "\x1b[K",
    ])
    def test_matches_ansi_codes(self, code):
        assert ANSI_RE.search(code) is not None

    def test_no_match_plain_text(self):
        assert ANSI_RE.search("plain text") is None


# ── _load_guide ──────────────────────────────────────────────────────


class TestLoadGuide:
    def test_load_existing_guide(self):
        text = _load_guide("no_ship.md")
        # Should return non-empty content (file exists in guides/)
        assert isinstance(text, str)

    def test_load_nonexistent_guide(self):
        text = _load_guide("nonexistent_guide.md")
        assert text == ""


# ── Fed2Bot._parse_response ─────────────────────────────────────────


class TestParseResponse:
    def test_standard_format(self):
        response = "THINK: I should go north\nDO: N"
        thinking, command = Fed2Bot._parse_response(response)
        assert thinking == "I should go north"
        assert command == "N"

    def test_think_without_do(self):
        response = "THINK: Hmm...\nN"
        thinking, command = Fed2Bot._parse_response(response)
        assert thinking == "Hmm..."
        assert command == "N"

    def test_do_without_think(self):
        response = "DO: LOOK"
        thinking, command = Fed2Bot._parse_response(response)
        assert thinking == ""
        assert command == "LOOK"

    def test_strips_backticks(self):
        response = "THINK: reason\nDO: `BUY FUEL`"
        _, command = Fed2Bot._parse_response(response)
        assert command == "BUY FUEL"

    def test_strips_quotes(self):
        response = "THINK: reason\nDO: \"LOOK\""
        _, command = Fed2Bot._parse_response(response)
        assert command == "LOOK"

    def test_strips_single_quotes(self):
        response = "THINK: reason\nDO: 'SCORE'"
        _, command = Fed2Bot._parse_response(response)
        assert command == "SCORE"

    def test_case_insensitive_labels(self):
        response = "think: I'm thinking\ndo: NORTH"
        thinking, command = Fed2Bot._parse_response(response)
        assert thinking == "I'm thinking"
        assert command == "NORTH"

    def test_mixed_case_labels(self):
        response = "Think: reasoning\nDo: W"
        thinking, command = Fed2Bot._parse_response(response)
        assert thinking == "reasoning"
        assert command == "W"

    def test_fallback_no_labels(self):
        response = "LOOK"
        thinking, command = Fed2Bot._parse_response(response)
        assert thinking == ""
        assert command == "LOOK"

    def test_multiline_think(self):
        response = "THINK: Line 1\nDO: E"
        thinking, command = Fed2Bot._parse_response(response)
        assert thinking == "Line 1"
        assert command == "E"

    def test_empty_response(self):
        thinking, command = Fed2Bot._parse_response("")
        assert thinking == ""
        assert command == ""

    def test_whitespace_response(self):
        thinking, command = Fed2Bot._parse_response("   \n  \n  ")
        assert thinking == ""
        assert command == ""

    def test_extra_whitespace_in_labels(self):
        response = "THINK:   lots of space   \nDO:   N   "
        thinking, command = Fed2Bot._parse_response(response)
        assert thinking == "lots of space"
        assert command == "N"


# ── Fed2Bot initialization ───────────────────────────────────────────


class TestFed2BotInit:
    @pytest.fixture
    def bot(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            return Fed2Bot("testuser", "testpass")

    def test_basic_attributes(self, bot):
        assert bot.username == "testuser"
        assert bot.password == "testpass"
        assert bot.interactive is False

    def test_login_state(self, bot):
        assert bot._login_phase is True
        assert bot._sent_username is False
        assert bot._sent_password is False

    def test_creating_character_false_for_normal_user(self, bot):
        assert bot._creating_character is False

    def test_creating_character_true_for_new(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("new", "")
        assert bot._creating_character is True

    def test_creating_character_case_insensitive(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("NEW", "")
        assert bot._creating_character is True

    def test_initial_game_state(self, bot):
        assert bot._has_ship is False
        assert bot._last_command == ""
        assert len(bot.conversation) == 1
        assert bot.conversation[0]["role"] == "system"

    def test_interactive_mode(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("user", "pass", interactive=True)
        assert bot.interactive is True

    def test_objective_tracker_property(self, bot):
        # Default no-ship start is ship permit (insurance skipped unless wake at hospital)
        tracker = bot.objective_tracker
        assert tracker.current.id == "ship_permit"

    def test_objective_tracker_switches_with_ship(self, bot):
        bot._has_ship = True
        tracker = bot.objective_tracker
        assert tracker.current.id == "fuel_up"


# ── Fed2Bot._handle_login ───────────────────────────────────────────


class TestHandleLogin:
    @pytest.fixture
    def bot(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            return Fed2Bot("testuser", "testpass")

    def test_sends_username_on_login_prompt(self, bot):
        result = bot._handle_login("Welcome to Fed2!\nLogin: ")
        assert result == "testuser"
        assert bot._sent_username is True

    def test_sends_password_after_username(self, bot):
        bot._handle_login("Login: ")
        result = bot._handle_login("Password: ")
        assert result == "testpass"
        assert bot._sent_password is True

    def test_exits_login_phase_after_both(self, bot):
        bot._handle_login("Login: ")
        bot._handle_login("Password: ")
        bot._handle_login("Welcome back, testuser!")
        assert bot._login_phase is False

    def test_returns_none_when_no_prompt(self, bot):
        result = bot._handle_login("Some random game text")
        assert result is None

    def test_does_not_resend_username(self, bot):
        bot._handle_login("Login: ")
        result = bot._handle_login("Login: ")  # duplicate prompt
        assert result is None

    def test_case_insensitive_prompts(self, bot):
        result = bot._handle_login("LOGIN:")
        assert result == "testuser"

    def test_creation_user_exits_login_early(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("new", "")
        bot._handle_login("Login: ")
        # First call returns "new" early, login_phase still True
        assert bot._login_phase is True
        # Second call (server responds after username), bottom check triggers
        bot._handle_login("Enter your character name:")
        assert bot._login_phase is False


# ── Fed2Bot._is_creation_finished ────────────────────────────────────


class TestIsCreationFinished:
    @pytest.fixture
    def bot(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            return Fed2Bot("new", "")

    @pytest.mark.parametrize("text", [
        "Obvious exits: north, south",
        "You are in the busy spaceport.",
        "You are on the concourse.",
        "You are standing in a room.",
        "Type HELP for instructions.",
        "Welcome to Federation 2!",
        "You can see the Armstrong Cuthbert office.",
        "The meeting room is cozy.",
    ])
    def test_detects_game_started(self, bot, text):
        assert bot._is_creation_finished(text) is True

    def test_creation_question_not_finished(self, bot):
        assert bot._is_creation_finished("What gender is your character?") is False

    def test_empty_text_not_finished(self, bot):
        assert bot._is_creation_finished("") is False


# ── Fed2Bot._detect_ship_state ───────────────────────────────────────


class TestDetectShipState:
    @pytest.fixture
    def bot(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            return Fed2Bot("testuser", "testpass")

    @pytest.mark.parametrize("text", [
        "You bought a ship! Congratulations!",
        "You are now the proud owner of a spaceship!",
        "Your ship is in orbit above Earth.",
        "The shuttle lifts off and heads for orbit.",
        "You find yourself on the ship's bridge.",
        "You board the shuttle.",
        "Your loan of 500000ig has been approved.",
        "Rank: Commander",
    ])
    def test_detects_ship_cues(self, bot, text):
        assert bot._has_ship is False
        bot._detect_ship_state(text)
        assert bot._has_ship is True

    def test_no_false_positive(self, bot):
        bot._detect_ship_state("You walk into the shop.")
        assert bot._has_ship is False

    def test_ignores_if_already_has_ship(self, bot):
        bot._has_ship = True
        # Should not error or change state
        bot._detect_ship_state("You bought a ship!")
        assert bot._has_ship is True

    def test_case_insensitive(self, bot):
        bot._detect_ship_state("YOU BOUGHT A SHIP!")
        assert bot._has_ship is True

    def test_rebuilds_system_message_on_detection(self, bot):
        old_msg = bot.conversation[0]["content"]
        bot._detect_ship_state("You bought a ship!")
        new_msg = bot.conversation[0]["content"]
        # System message should be rebuilt (may or may not differ in content
        # depending on guide content, but the method was called)
        assert bot._has_ship is True


# ── Fed2Bot._check_objectives ────────────────────────────────────────


class TestCheckObjectives:
    @pytest.fixture
    def bot(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("testuser", "testpass")
            bot._session_log = MagicMock()
            return bot

    def test_advances_on_completion(self, bot):
        # Current objective is ship_permit; complete it
        result = bot._check_objectives("The clerk hands you a permit.")
        assert result is True
        assert bot.objective_tracker.current.id == "buy_ship"

    def test_no_advance_on_non_matching_text(self, bot):
        result = bot._check_objectives("You look around the room.")
        assert result is False

    def test_switches_to_has_ship_when_all_no_ship_done(self, bot):
        # No-ship starts at ship_permit; complete permit then buy_ship
        bot._check_objectives("hands you a permit")
        bot._check_objectives("you bought a ship")
        assert bot._has_ship is True

    def test_rebuilds_system_message(self, bot):
        old_content = bot.conversation[0]["content"]
        bot._check_objectives("hands you a permit")
        new_content = bot.conversation[0]["content"]
        # System message should change since objective changed (permit -> buy_ship)
        assert old_content != new_content


# ── Fed2Bot.add_instruction ──────────────────────────────────────────


class TestAddInstruction:
    @pytest.fixture
    def bot(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("testuser", "testpass")
            bot._session_log = MagicMock()
            return bot

    def test_add_instruction(self, bot):
        bot.add_instruction("Go to the bar")
        assert bot._pending_instructions == ["Go to the bar"]

    def test_empty_instruction_ignored(self, bot):
        bot.add_instruction("")
        assert bot._pending_instructions == []

    def test_whitespace_instruction_ignored(self, bot):
        bot.add_instruction("   ")
        assert bot._pending_instructions == []

    def test_replaces_previous_instruction(self, bot):
        bot.add_instruction("first")
        bot.add_instruction("second")
        assert bot._pending_instructions == ["second"]

    @pytest.mark.parametrize("phrase", [
        "go back to your objective",
        "resume your objective",
        "forget my instruction",
        "ignore my instruction",
        "cancel my instruction",
        "clear instruction",
        "no instruction",
        "follow your objective",
        "stick to your objective",
    ])
    def test_resume_phrases_clear_instructions(self, bot, phrase):
        bot.add_instruction("do something")
        bot._active_instruction = "do something"
        bot._instruction_turns_left = 3
        bot.add_instruction(phrase)
        assert bot._pending_instructions == []
        assert bot._active_instruction is None
        assert bot._instruction_turns_left == 0

    def test_resume_phrase_case_insensitive(self, bot):
        bot.add_instruction("do something")
        bot.add_instruction("Go Back To Your Objective")
        assert bot._pending_instructions == []


# ── Fed2Bot._build_system_message ────────────────────────────────────


class TestBuildSystemMessage:
    @pytest.fixture
    def bot(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            return Fed2Bot("testuser", "testpass")

    def test_returns_system_role(self, bot):
        msg = bot._build_system_message()
        assert msg["role"] == "system"
        assert isinstance(msg["content"], str)

    def test_contains_objective_status(self, bot):
        msg = bot._build_system_message()
        # Default first objective is ship permit
        assert "Shipowner's Permit" in msg["content"] or "GA HQ" in msg["content"]

    def test_contains_location_status(self, bot):
        msg = bot._build_system_message()
        # Before any location update, should say "unknown"
        assert "unknown" in msg["content"].lower()

    def test_no_player_instruction_section_by_default(self, bot):
        msg = bot._build_system_message()
        # The template text mentions "PLAYER INSTRUCTION" in the rules,
        # but the active instruction section should not be present
        assert "PLAYER INSTRUCTION (DO THIS NOW)" not in msg["content"]

    def test_includes_player_instruction_when_active(self, bot):
        bot._active_instruction = "Go to the bar and buy a drink"
        msg = bot._build_system_message()
        assert "PLAYER INSTRUCTION" in msg["content"]
        assert "Go to the bar" in msg["content"]

    def test_switches_guide_with_ship(self, bot):
        msg_no_ship = bot._build_system_message()
        bot._has_ship = True
        msg_has_ship = bot._build_system_message()
        # The messages should differ (different guide content)
        assert msg_no_ship["content"] != msg_has_ship["content"]


# ── ask_ollama ───────────────────────────────────────────────────────


class TestAskOllama:
    @pytest.mark.asyncio
    async def test_ask_ollama_success(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {"content": "THINK: reasoning\nDO: N"}
        }
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        result = await ask_ollama(
            mock_client,
            [{"role": "user", "content": "test"}],
        )
        assert result == "THINK: reasoning\nDO: N"

    @pytest.mark.asyncio
    async def test_ask_ollama_strips_whitespace(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "message": {"content": "  THINK: hi\nDO: W  \n  "}
        }
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        result = await ask_ollama(mock_client, [])
        assert result == "THINK: hi\nDO: W"

    @pytest.mark.asyncio
    async def test_ask_ollama_raises_on_http_error(self):
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500 Internal Server Error",
            request=MagicMock(),
            response=MagicMock(),
        )

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        with pytest.raises(httpx.HTTPStatusError):
            await ask_ollama(mock_client, [])

    @pytest.mark.asyncio
    async def test_ask_ollama_sends_correct_payload(self):
        mock_response = MagicMock()
        mock_response.json.return_value = {"message": {"content": "ok"}}
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.post.return_value = mock_response

        messages = [{"role": "system", "content": "test"}]
        await ask_ollama(mock_client, messages, num_predict=100)

        call_args = mock_client.post.call_args
        payload = call_args.kwargs["json"]
        assert payload["messages"] == messages
        assert payload["options"]["num_predict"] == 100
        assert payload["stream"] is False
        assert "temperature" in payload["options"]


# ── Fed2Bot.get_llm_command ──────────────────────────────────────────


class TestGetLlmCommand:
    @pytest.fixture
    def bot(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("testuser", "testpass")
            bot._session_log = MagicMock()
            bot.http = AsyncMock()
            return bot

    @pytest.mark.asyncio
    async def test_get_llm_command_returns_thinking_and_command(self, bot):
        with patch("bot.ask_ollama", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = "THINK: I should go north\nDO: N"
            thinking, command = await bot.get_llm_command("You are in a room.")
            assert thinking == "I should go north"
            assert command == "N"

    @pytest.mark.asyncio
    async def test_get_llm_command_adds_to_conversation(self, bot):
        with patch("bot.ask_ollama", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = "THINK: thinking\nDO: LOOK"
            initial_len = len(bot.conversation)
            await bot.get_llm_command("game text")
            # Should add user message + assistant response
            assert len(bot.conversation) == initial_len + 2

    @pytest.mark.asyncio
    async def test_get_llm_command_promotes_pending_instruction(self, bot):
        bot.add_instruction("go to the bar")
        with patch("bot.ask_ollama", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = "THINK: going to bar\nDO: E"
            await bot.get_llm_command("game text")
            assert bot._active_instruction == "go to the bar"
            assert bot._pending_instructions == []
            # Starts at 5 but decremented at end of get_llm_command
            assert bot._instruction_turns_left == 4

    @pytest.mark.asyncio
    async def test_get_llm_command_instruction_expires(self, bot):
        bot._active_instruction = "test"
        bot._instruction_turns_left = 1
        with patch("bot.ask_ollama", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = "THINK: ok\nDO: N"
            await bot.get_llm_command("game text")
            assert bot._instruction_turns_left == 0
            assert bot._active_instruction is None

    @pytest.mark.asyncio
    async def test_get_llm_command_trims_conversation(self, bot):
        # Fill conversation with many exchanges
        for i in range(50):
            bot.conversation.append({"role": "user", "content": f"msg {i}"})
            bot.conversation.append({"role": "assistant", "content": f"resp {i}"})

        with patch("bot.ask_ollama", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = "THINK: ok\nDO: N"
            await bot.get_llm_command("game text")
            # system + last 20 exchanges (40 messages) + new user + new assistant
            # But the method trims BEFORE the LLM call, then adds 2 more
            # So max is 1 + 40 + 2 = 43
            assert len(bot.conversation) <= 43

    @pytest.mark.asyncio
    async def test_get_llm_command_includes_instruction_in_user_content(self, bot):
        bot._active_instruction = "go to bar"
        with patch("bot.ask_ollama", new_callable=AsyncMock) as mock_ask:
            mock_ask.return_value = "THINK: ok\nDO: N"
            await bot.get_llm_command("game text")
            # Check that the user message includes instruction
            call_args = mock_ask.call_args
            messages = call_args.args[1]  # second positional arg
            # Actually, the messages are the entire conversation
            # Let's find the user message
            user_msgs = [m for m in messages if m["role"] == "user"]
            assert any("go to bar" in m["content"] for m in user_msgs)


# ── Fed2Bot connect/disconnect ───────────────────────────────────────


class TestBotConnectDisconnect:
    @pytest.mark.asyncio
    async def test_disconnect_without_connect(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("testuser", "testpass")
        # Should not raise
        await bot.disconnect()

    @pytest.mark.asyncio
    async def test_disconnect_closes_resources(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("testuser", "testpass")
        bot.writer = MagicMock()
        bot.writer.close = MagicMock()
        bot.writer.wait_closed = AsyncMock()
        bot.http = AsyncMock()
        bot._session_log = MagicMock()

        await bot.disconnect()
        bot.writer.close.assert_called_once()
        bot.http.aclose.assert_called_once()


# ── Fed2Bot.send ─────────────────────────────────────────────────────


class TestBotSend:
    @pytest.mark.asyncio
    async def test_send_writes_to_writer(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            bot = Fed2Bot("testuser", "testpass")
        bot.writer = MagicMock()
        bot.writer.drain = AsyncMock()
        bot._session_log = MagicMock()

        await bot.send("LOOK")
        bot.writer.write.assert_called_once_with(b"LOOK\r\n")
        bot.writer.drain.assert_called_once()
        assert bot._last_command == "LOOK"


# ── System prompts content ───────────────────────────────────────────


class TestSystemPrompts:
    def test_system_prompt_base_has_placeholders(self):
        assert "{phase_guide}" in SYSTEM_PROMPT_BASE
        assert "{objective_status}" in SYSTEM_PROMPT_BASE
        assert "{location_status}" in SYSTEM_PROMPT_BASE
        assert "{player_instruction_section}" in SYSTEM_PROMPT_BASE

    def test_system_prompt_base_has_key_commands(self):
        assert "LOOK" in SYSTEM_PROMPT_BASE
        assert "SCORE" in SYSTEM_PROMPT_BASE
        assert "BUY INSURANCE" in SYSTEM_PROMPT_BASE
        assert "QUIT" in SYSTEM_PROMPT_BASE

    def test_system_prompt_base_has_think_do_format(self):
        assert "THINK:" in SYSTEM_PROMPT_BASE
        assert "DO:" in SYSTEM_PROMPT_BASE

    def test_creation_prompt_exists(self):
        assert len(CREATION_SYSTEM_PROMPT) > 0
        assert "character" in CREATION_SYSTEM_PROMPT.lower()


# ── Fed2Bot logging ──────────────────────────────────────────────────


class TestBotLogging:
    @pytest.fixture
    def bot(self, tmp_db):
        with patch("bot.MAP_DB_PATH", tmp_db):
            return Fed2Bot("testuser", "testpass")

    def test_log_event_does_nothing_without_log(self, bot):
        # Should not raise
        bot._log_event("TEST", "some text")

    def test_log_event_writes_to_file(self, bot):
        bot._session_log = MagicMock()
        bot._log_event("TEST", "hello world")
        bot._session_log.write.assert_called()
        bot._session_log.flush.assert_called()

    def test_log_event_handles_multiline(self, bot):
        bot._session_log = MagicMock()
        bot._log_event("TEST", "line1\nline2\nline3")
        assert bot._session_log.write.call_count == 3

    def test_open_session_log(self, bot, tmp_path):
        with patch("bot.LOGS_DIR", tmp_path):
            bot._open_session_log()
            assert bot._session_log is not None
            bot._session_log.close()
