# Falken

An AI bot that plays [Federation 2](https://federation2.com/) using a local [Ollama](https://ollama.com/) LLM.

Named after Professor Falken from *WarGames* — "Shall we play a game?"

## How it works

Falken connects to the Federation 2 game server via TCP (telnet protocol), reads the game's text output, feeds it to a local Ollama model (default: `qwen2.5:14b-instruct-q4_K_M`), and sends back whatever command the model decides on.

The LLM has a system prompt loaded with Fed2 game knowledge — commands, progression ranks, early-game strategy for hauling cargo, etc.

## Setup

```bash
pip install -r requirements.txt
```

Make sure Ollama is running locally with a qwen2.5 model:
```bash
ollama list  # verify the model is available
```

## Usage

### Autopilot mode (LLM plays fully autonomously)
```bash
python bot.py -u <character_name> -p <password>
```

### Interactive mode (LLM suggests, you decide)
```bash
python bot.py -u <character_name> -p <password> -i
```

### Create a new character
```bash
python bot.py -u new
```

### Environment variables

Instead of CLI flags, you can set:
- `FED2_USERNAME` / `FED2_PASSWORD` — login credentials
- `FED2_HOST` / `FED2_PORT` — server (default: `play.federation2.com:30003`)
- `OLLAMA_URL` — Ollama API (default: `http://localhost:11434`)
- `OLLAMA_MODEL` — model name (default: `qwen2.5:14b-instruct-q4_K_M`)
- `READ_SETTLE_DELAY` — seconds to wait for server output (default: `2.0`)
- `CONTEXT_LINES` — max lines of game history in LLM context (default: `80`)

### Flags

| Flag | Description |
|------|-------------|
| `-u`, `--username` | Character name |
| `-p`, `--password` | Password |
| `-i`, `--interactive` | Interactive mode |
| `-v`, `--verbose` | Debug logging |
