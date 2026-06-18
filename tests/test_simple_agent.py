"""
SimpleAgent unit tests

Testing strategy:
  - For tests that pass an api_key: use a real ChatOpenAI instance + mock invoke()
    to avoid actual API calls (chain = prompt | llm and RunnableWithMessageHistory
    all work with real LangChain objects).
  - For init tests without an api_key: class-level mock of ChatOpenAI
    (because __init__ validates credentials).
  - Covers initialization, message sending, history management, and session isolation.
"""

import os
import sys
from unittest.mock import patch, MagicMock

import pytest

# ---------- Ensure src can be imported ----------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ================================================================
# Common Fixture: returns an initialized SimpleAgent (with mocked invoke)
# ================================================================

@pytest.fixture
def agent():
    """
    Returns a SimpleAgent instance with ChatOpenAI.invoke mocked
    so no real API call is made.
    Uses a real ChatOpenAI object (constructor only stores config,
    no network — as long as api_key is provided).
    """
    from src.SimpleAgent import SimpleAgent
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import AIMessage

    fake_aimsg = AIMessage(content="I am Doubao, your smart assistant.")
    with patch.object(ChatOpenAI, "invoke", return_value=fake_aimsg):
        yield SimpleAgent(
            api_key="test-key",
            base_url="https://test.api.com/v3",
            model="test-model",
        )


# ================================================================
# Test cases: SimpleAgent.__init__
# ================================================================

class TestInit:
    """Initialization logic — tests without api_key need class-level ChatOpenAI mock"""

    def test_init_defaults(self):
        """Default parameters: object attributes are set correctly when api_key is passed"""
        from src.SimpleAgent import SimpleAgent
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import AIMessage

        with patch.object(ChatOpenAI, "invoke", return_value=AIMessage(content="")):
            agent = SimpleAgent(
                api_key="test-key",
                base_url="https://test.api.com/v3",
                model="test-model",
            )
        assert agent.model == "test-model"
        assert agent.api_key == "test-key"
        assert agent.base_url == "https://test.api.com/v3"
        assert agent.temperature == 0.7
        assert agent.max_tokens == 1000
        assert agent.system_prompt == "You are a helpful AI assistant."
        assert agent._store == {}

    def test_init_custom_params(self):
        """Custom parameters override defaults"""
        from src.SimpleAgent import SimpleAgent
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import AIMessage

        with patch.object(ChatOpenAI, "invoke", return_value=AIMessage(content="")):
            agent = SimpleAgent(
                model="doubao-pro-128k",
                api_key="custom-key",
                base_url="https://custom.api.com/v3",
                temperature=0.3,
                max_tokens=2000,
                system_prompt="You are a Chinese assistant.",
            )
        assert agent.model == "doubao-pro-128k"
        assert agent.api_key == "custom-key"
        assert agent.base_url == "https://custom.api.com/v3"
        assert agent.temperature == 0.3
        assert agent.max_tokens == 2000
        assert agent.system_prompt == "You are a Chinese assistant."

    def test_init_from_env(self):
        """Environment variables take effect as defaults"""
        # Manually manage env to avoid Windows patch.dict 32767-char limit
        saved = {
            k: os.environ.pop(k, None)
            for k in ("VOLCENGINE_API_KEY", "VOLCENGINE_BASE_URL", "VOLCENGINE_MODEL")
        }
        os.environ["VOLCENGINE_API_KEY"] = "env-key"
        os.environ["VOLCENGINE_BASE_URL"] = "https://env.api.com/v3"
        os.environ["VOLCENGINE_MODEL"] = "env-model"
        try:
            # No api_key passed — ChatOpenAI.__init__ would try to create a client,
            # so use class-level mock
            with patch("src.SimpleAgent.ChatOpenAI") as mock_cls:
                from src.SimpleAgent import SimpleAgent
                agent = SimpleAgent()
                mock_cls.assert_called_once()
                assert agent.model == "env-model"
                assert agent.api_key == "env-key"
                assert agent.base_url == "https://env.api.com/v3"
        finally:
            for k in ("VOLCENGINE_API_KEY", "VOLCENGINE_BASE_URL", "VOLCENGINE_MODEL"):
                v = saved.get(k)
                if v is not None:
                    os.environ[k] = v
                else:
                    os.environ.pop(k, None)

    def test_init_no_env_no_args(self):
        """No env vars and no args: uses built-in fallback values"""
        # Manually manage env to avoid Windows patch.dict 32767-char limit
        saved = {
            k: os.environ.pop(k, None)
            for k in ("VOLCENGINE_API_KEY", "VOLCENGINE_BASE_URL", "VOLCENGINE_MODEL",
                      "OPENAI_API_KEY", "OPENAI_ADMIN_KEY")
        }
        try:
            with patch("src.SimpleAgent.ChatOpenAI"):
                from src.SimpleAgent import SimpleAgent
                agent = SimpleAgent()
            assert agent.api_key == ""
            assert agent.base_url == "https://ark.cn-beijing.volces.com/api/v3"
            assert agent.model == "doubao-pro-32k"
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v


# ================================================================
# Test cases: SimpleAgent.chat
# ================================================================

class TestChat:

    def test_chat_returns_content(self, agent):
        """chat method returns the AI reply text"""
        reply = agent.chat("Hello")
        assert reply == "I am Doubao, your smart assistant."

    def test_chat_stores_history(self, agent):
        """After chat, get_history contains user message + AI reply"""
        agent.chat("Hello", session_id="s1")
        history = agent.get_history("s1")
        assert len(history) == 2
        assert history[0].type == "human"
        assert "Hello" in history[0].content
        assert history[1].type == "ai"
        assert history[1].content == "I am Doubao, your smart assistant."

    def test_chat_accumulates_history(self, agent):
        """Multiple rounds of chat accumulate history"""
        agent.chat("Round 1", session_id="s1")
        agent.chat("Round 2", session_id="s1")
        history = agent.get_history("s1")
        assert len(history) == 4

    def test_empty_message(self, agent):
        """Sending an empty string does not raise an error"""
        reply = agent.chat("")
        assert reply == "I am Doubao, your smart assistant."


# ================================================================
# Test cases: Session isolation
# ================================================================

class TestSessionIsolation:

    def test_different_sessions_independent(self, agent):
        """Different session_id values have independent histories"""
        agent.chat("Session A message", session_id="session_a")
        agent.chat("Session B message", session_id="session_b")

        hist_a = agent.get_history("session_a")
        hist_b = agent.get_history("session_b")

        assert len(hist_a) == 2
        assert len(hist_b) == 2
        assert "Session A" in hist_a[0].content
        assert "Session B" in hist_b[0].content

    def test_default_session(self, agent):
        """Omitting session_id defaults to 'default'"""
        agent.chat("Default session")
        agent.chat("Another default", session_id="default")
        history = agent.get_history()
        assert len(history) == 4
        assert history[0].content == "Default session"
        assert history[2].content == "Another default"


# ================================================================
# Test cases: get_history / clear_history
# ================================================================

class TestHistoryManagement:

    def test_get_history_empty_new_session(self, agent):
        """An unused session ID returns an empty list"""
        history = agent.get_history("nonexistent")
        assert history == []

    def test_clear_history(self, agent):
        """clear_history clears the specified session"""
        agent.chat("Hello", session_id="s1")
        assert len(agent.get_history("s1")) > 0
        agent.clear_history("s1")
        assert agent.get_history("s1") == []

    def test_clear_history_does_not_affect_others(self, agent):
        """Clearing one session does not affect others"""
        agent.chat("A's message", session_id="sA")
        agent.chat("B's message", session_id="sB")
        agent.clear_history("sA")
        assert agent.get_history("sA") == []
        assert len(agent.get_history("sB")) == 2

    def test_clear_nonexistent_session(self, agent):
        """Clearing a non-existent session does not raise an error"""
        agent.clear_history("ghost_session")
