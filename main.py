"""
SimpleAgent demo entry point

Usage:
    1. Copy .env.example to .env and fill in your Volcengine API key
    2. pip install -r requirements.txt
    3. python main.py
"""

from src.SimpleAgent import SimpleAgent
from dotenv import load_dotenv
import os

# Load environment variables from .env
load_dotenv()


def main():
    """
    Main function: create a SimpleAgent instance and run a demo conversation.
    """
    # ---------- Step 1: Check that the API key is configured ----------
    api_key = os.getenv("VOLCENGINE_API_KEY", "")
    if not api_key:
        print("=" * 60)
        print("WARNING: VOLCENGINE_API_KEY environment variable not found!")
        print("Copy .env.example to .env and fill in your Volcengine API key.")
        print("=" * 60)
        return

    # ---------- Step 2: Initialize the Agent ----------
    # Config priority: constructor arg > environment variable (.env) > built-in default
    print("Initializing SimpleAgent ...")
    agent = SimpleAgent()

    # ---------- Step 3: Run the demo conversation ----------
    print("\n" + "=" * 60)
    print("Demo conversation (session ID: demo_session)")
    print("=" * 60)

    # Round 1: greeting
    user_input_1 = "Hello! Who are you?"
    print(f"\nUser: {user_input_1}")
    reply_1 = agent.chat(user_input_1, session_id="demo_session")
    print(f"AI: {reply_1}")

    # Round 2: test memory recall (agent should remember the previous turn)
    user_input_2 = "What did I just ask you?"
    print(f"\nUser: {user_input_2}")
    reply_2 = agent.chat(user_input_2, session_id="demo_session")
    print(f"AI: {reply_2}")

    # ---------- Step 4: Print the full conversation history ----------
    print("\n" + "=" * 60)
    print("Full conversation history for demo_session:")
    print("=" * 60)
    history = agent.get_history("demo_session")
    for i, msg in enumerate(history, 1):
        # Each message has a type (human/ai/system) and content (text)
        role = "User" if msg.type == "human" else "AI" if msg.type == "ai" else msg.type
        print(f"  [{i}] {role}: {msg.content}")


if __name__ == "__main__":
    main()
