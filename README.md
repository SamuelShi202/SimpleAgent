# SimpleAgent

A lightweight AI Agent framework built on [LangChain](https://www.langchain.com/), powered by the **Doubao** large language model via **Volcengine Ark** (ByteDance's cloud AI platform).

## Features

- **Multi-session conversations** — chat with different session IDs; each session has an independent history
- **Conversation memory** — the agent remembers previous turns within the same session
- **Custom system prompts** — define the agent's role and behavior
- **Configurable generation** — control temperature, max tokens, model selection
- **OpenAI-compatible API** — works with any LLM provider that supports the OpenAI API format (Doubao, DeepSeek, GPT, etc.)

## Quick Start

### 1. Prerequisites

- Python 3.13+
- A Volcengine Ark API key ([create one here](https://console.volcengine.com/ark/))

### 2. Setup

```bash
# Clone or navigate to the project
cd SimpleAgent

# Copy and edit the environment config
cp .env.example .env
# Fill in your VOLCENGINE_API_KEY in .env

# Install dependencies (use domestic mirror in China)
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. Run the demo

```bash
python main.py
```

Expected output:

```
Initializing SimpleAgent ...

============================================================
Demo conversation (session ID: demo_session)
============================================================

User: Hello! Who are you?
AI: [Doubao replies]

User: What did I just ask you?
AI: [Doubao recalls and replies]

============================================================
Full conversation history for demo_session:
============================================================
  [1] User: Hello! Who are you?
  [2] AI: ...
  [3] User: What did I just ask you?
  [4] AI: ...
```

## Usage

### Basic usage

```python
from src.SimpleAgent import SimpleAgent

# Create an agent (config reads from .env by default)
agent = SimpleAgent()

# Chat with automatic history management
reply = agent.chat("Hello!")
print(reply)

# The agent remembers the conversation
reply2 = agent.chat("What did I just say?")
print(reply2)
```

### Custom configuration

```python
agent = SimpleAgent(
    model="doubao-pro-128k",       # model name or Volcengine endpoint ID
    api_key="your-api-key",        # Volcengine API key
    base_url="https://ark.cn-beijing.volces.com/api/v3",  # API base URL
    temperature=0.3,               # lower = more deterministic
    max_tokens=2000,               # max response length
    system_prompt="You are a helpful Chinese assistant.",
)
```

### Multi-session conversations

```python
# Session A
agent.chat("What's the weather like?", session_id="session_a")

# Session B — completely independent history
agent.chat("Tell me a joke.", session_id="session_b")

# Retrieve session history
history = agent.get_history("session_a")

# Clear session history
agent.clear_history("session_a")
```

## Project Structure

```
SimpleAgent/
├── src/
│   ├── SimpleAgent.py       # Core agent class
│   └── __init__.py
├── tests/
│   ├── test_simple_agent.py # 14 unit tests (pytest)
│   └── __init__.py
├── main.py                  # Demo entry point
├── .env.example             # Environment config template
├── requirements.txt         # Python dependencies
└── README.md
```

## API Reference

### `SimpleAgent.__init__()`

| Parameter      | Type   | Default                                                      | Description                        |
|----------------|--------|--------------------------------------------------------------|------------------------------------|
| `model`        | `str`  | `os.getenv("VOLCENGINE_MODEL", "doubao-pro-32k")`            | Model name or endpoint ID          |
| `api_key`      | `str`  | `os.getenv("VOLCENGINE_API_KEY", "")`                        | API key                            |
| `base_url`     | `str`  | `os.getenv("VOLCENGINE_BASE_URL")` or `https://ark.cn-beijing.volces.com/api/v3` | API base URL      |
| `temperature`  | `float`| `0.7`                                                        | Sampling temperature (0.0–1.0)     |
| `max_tokens`   | `int`  | `1000`                                                       | Max tokens per generation          |
| `system_prompt`| `str`  | `"You are a helpful AI assistant."`                          | System prompt                      |

### `SimpleAgent.chat(message, session_id)`

| Parameter    | Type   | Default     | Description                    |
|-------------|--------|-------------|--------------------------------|
| `message`   | `str`  | required    | The user's input message       |
| `session_id`| `str`  | `"default"` | Session identifier             |

**Returns:** `str` — the AI reply text.

### `SimpleAgent.get_history(session_id)`

| Parameter    | Type   | Default     | Description          |
|-------------|--------|-------------|----------------------|
| `session_id`| `str`  | `"default"` | Session identifier   |

**Returns:** `List[BaseMessage]` — ordered list of messages (each with `.type` and `.content`).

### `SimpleAgent.clear_history(session_id)`

| Parameter    | Type   | Default     | Description          |
|-------------|--------|-------------|----------------------|
| `session_id`| `str`  | `"default"` | Session identifier   |

**Returns:** `None`

## Environment Variables

| Variable              | Required | Description                   | Default                                                   |
|-----------------------|----------|-------------------------------|-----------------------------------------------------------|
| `VOLCENGINE_API_KEY`  | Yes      | Volcengine Ark API key        | —                                                         |
| `VOLCENGINE_BASE_URL` | No       | API endpoint base URL         | `https://ark.cn-beijing.volces.com/api/v3`                |
| `VOLCENGINE_MODEL`    | No       | Model name or endpoint ID     | `doubao-pro-32k`                                          |

## Running Tests

```bash
# Install test dependencies
pip install pytest pytest-mock -i https://pypi.tuna.tsinghua.edu.cn/simple

# Run all tests
python -m pytest tests/ -v
```

14 unit tests covering:

- **Initialization** — default params, custom params, env vars, fallback values
- **Chat** — reply content, history storage, multi-turn accumulation, empty message handling
- **Session isolation** — independent histories per session ID
- **History management** — get, clear, cross-session isolation, non-existent session

## Switching to a Different LLM

SimpleAgent uses `langchain-openai`'s `ChatOpenAI`, which means you can point it to any OpenAI-compatible API. Just change the `base_url` and `api_key`:

```python
# DeepSeek
agent = SimpleAgent(
    model="deepseek-chat",
    api_key="sk-xxx",
    base_url="https://api.deepseek.com",
)

# OpenAI
agent = SimpleAgent(
    model="gpt-4o-mini",
    api_key="sk-xxx",
    base_url="https://api.openai.com/v1",
)
```

Or set the corresponding environment variables in `.env`.

## License

MIT
