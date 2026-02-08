"""Tests for config.py — environment-based configuration."""

import importlib
import os


class TestConfigDefaults:
    """Verify default values when no env vars are set."""

    def test_fed2_host_default(self):
        import config
        assert config.FED2_HOST == os.environ.get("FED2_HOST", "play.federation2.com")

    def test_fed2_port_default(self):
        import config
        assert config.FED2_PORT == int(os.environ.get("FED2_PORT", "30003"))

    def test_ollama_url_default(self):
        import config
        assert config.OLLAMA_URL == os.environ.get("OLLAMA_URL", "http://localhost:11434")

    def test_ollama_model_default(self):
        import config
        assert config.OLLAMA_MODEL == os.environ.get("OLLAMA_MODEL", "qwen2.5:14b-instruct-q4_K_M")

    def test_read_settle_delay_is_float(self):
        import config
        assert isinstance(config.READ_SETTLE_DELAY, float)

    def test_context_lines_is_int(self):
        import config
        assert isinstance(config.CONTEXT_LINES, int)
        assert config.CONTEXT_LINES > 0

    def test_map_db_path_is_string(self):
        import config
        assert isinstance(config.MAP_DB_PATH, str)
        assert config.MAP_DB_PATH.endswith("fed2map.db") or "MAP_DB_PATH" in os.environ


class TestConfigEnvOverride:
    """Verify that environment variables override defaults."""

    def test_fed2_host_from_env(self, monkeypatch):
        monkeypatch.setenv("FED2_HOST", "test.example.com")
        import config
        importlib.reload(config)
        assert config.FED2_HOST == "test.example.com"

    def test_fed2_port_from_env(self, monkeypatch):
        monkeypatch.setenv("FED2_PORT", "9999")
        import config
        importlib.reload(config)
        assert config.FED2_PORT == 9999

    def test_context_lines_from_env(self, monkeypatch):
        monkeypatch.setenv("CONTEXT_LINES", "200")
        import config
        importlib.reload(config)
        assert config.CONTEXT_LINES == 200

    def test_read_settle_delay_from_env(self, monkeypatch):
        monkeypatch.setenv("READ_SETTLE_DELAY", "5.0")
        import config
        importlib.reload(config)
        assert config.READ_SETTLE_DELAY == 5.0

    def test_credentials_from_env(self, monkeypatch):
        monkeypatch.setenv("FED2_USERNAME", "testuser")
        monkeypatch.setenv("FED2_PASSWORD", "testpass")
        import config
        importlib.reload(config)
        assert config.FED2_USERNAME == "testuser"
        assert config.FED2_PASSWORD == "testpass"
