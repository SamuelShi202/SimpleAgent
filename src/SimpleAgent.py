"""
SimpleAgent — Lightweight AI Agent class

Built on LangChain, calls the Doubao LLM via Volcengine Ark.
Supports multi-session conversation history, custom system prompts,
temperature and max token control.

Dependencies:
    - langchain-openai  (Doubao API is OpenAI-compatible)
    - langchain-community
    - python-dotenv
"""

from langchain_openai import ChatOpenAI
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import BaseMessage
from dotenv import load_dotenv
import os
from typing import Optional, List

# Load environment variables from .env on startup
load_dotenv()


class SimpleAgent:
    """
    A simple AI Agent wrapper with multi-session conversation history.

    Usage:
        agent = SimpleAgent()
        reply = agent.chat("Hello, how are you?")
        print(reply)
    """

    def __init__(
        self,
        model: str = None,
        api_key: str = None,
        base_url: str = None,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        system_prompt: str = "You are a helpful AI assistant."
    ):
        """
        Initialize a SimpleAgent instance.

        Args:
            model       : Doubao model name or Volcengine endpoint model ID.
                          Defaults to env var VOLCENGINE_MODEL.
            api_key     : Volcengine API Key.
                          Defaults to env var VOLCENGINE_API_KEY.
            base_url    : Volcengine API base URL.
                          Defaults to env var VOLCENGINE_BASE_URL,
                          fallback to https://ark.cn-beijing.volces.com/api/v3
            temperature : Sampling temperature (0.0 ~ 1.0), higher = more creative.
            max_tokens  : Maximum tokens per generation.
            system_prompt: System prompt defining the agent's base behavior.
        """
        # ---------- Step 1: Read config (constructor arg > env var > default) ----------
        self.model = model or os.getenv("VOLCENGINE_MODEL", "doubao-pro-32k")
        self.api_key = api_key or os.getenv("VOLCENGINE_API_KEY", "")
        self.base_url = (
            base_url
            or os.getenv("VOLCENGINE_BASE_URL")
            or "https://ark.cn-beijing.volces.com/api/v3"
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

        # ---------- Step 2: Initialize the LLM (Doubao via OpenAI-compatible API) ----------
        # Volcengine Ark provides an OpenAI-compatible API,
        # so we reuse langchain-openai's ChatOpenAI.
        self.llm = ChatOpenAI(
            model=self.model,
            openai_api_key=self.api_key,
            openai_api_base=self.base_url,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # ---------- Step 3: Build the prompt template ----------
        # system → system role definition
        # history → conversation history placeholder (injected by RunnableWithMessageHistory)
        # input → the user's current input
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ])

        # ---------- Step 4: Compose the LLM and prompt template into a chain ----------
        # chain = prompt | llm  means: input flows through prompt formatting → LLM inference
        self.chain = self.prompt | self.llm

        # ---------- Step 5: Wrap the chain with history management ----------
        # RunnableWithMessageHistory automatically maintains the "history" field
        # across conversation turns.
        self.chain_with_history = RunnableWithMessageHistory(
            self.chain,
            self._get_chat_history,          # callback: retrieve history by session_id
            input_messages_key="input",       # key for user input
            history_messages_key="history",   # key for chat history
        )

        # ---------- Step 6: Session history storage ----------
        # key = session_id, value = ChatMessageHistory object
        self._store: dict[str, ChatMessageHistory] = {}

    # ------------------------------------------------------------------
    # Internal: retrieve or create chat history for a given session
    # ------------------------------------------------------------------
    def _get_chat_history(self, session_id: str) -> ChatMessageHistory:
        """
        Get the ChatMessageHistory object for the given session_id.
        If the session_id does not exist, creates a new empty history.

        Args:
            session_id : Unique session identifier

        Returns:
            ChatMessageHistory instance
        """
        if session_id not in self._store:
            self._store[session_id] = ChatMessageHistory()
        return self._store[session_id]

    # ------------------------------------------------------------------
    # Public: send a message and get a reply
    # ------------------------------------------------------------------
    def chat(self, message: str, session_id: str = "default") -> str:
        """
        Send a message to the agent and get a reply.
        Automatically maintains the conversation history for this session.

        Args:
            message    : The user's input text
            session_id : Session ID (different sessions have independent histories)

        Returns:
            The AI reply text
        """
        # Invoke the history-aware chain with user input and session ID
        response = self.chain_with_history.invoke(
            {"input": message},
            config={"configurable": {"session_id": session_id}},
        )
        # Extract the text content from the AIMessage object
        return response.content

    # ------------------------------------------------------------------
    # Public: get the full conversation history for a session
    # ------------------------------------------------------------------
    def get_history(self, session_id: str = "default") -> List[BaseMessage]:
        """
        Get the complete message history for the given session ID.

        Args:
            session_id : Session ID

        Returns:
            List of message objects (each has type / content attributes)
        """
        history = self._get_chat_history(session_id)
        return history.messages

    # ------------------------------------------------------------------
    # Public: clear the conversation history for a session
    # ------------------------------------------------------------------
    def clear_history(self, session_id: str = "default") -> None:
        """
        Clear the conversation history for the given session.
        The session storage key is not deleted.

        Args:
            session_id : Session ID
        """
        history = self._get_chat_history(session_id)
        history.clear()
