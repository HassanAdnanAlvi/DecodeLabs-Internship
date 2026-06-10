# =============================================================================
# Project 1: Rule-Based AI Chatbot
# Architecture: Input → Process → Output (IPO)
# Lookup complexity: O(1) via dict.get()
# =============================================================================

# ── Knowledge Base ────────────────────────────────────────────────────────────
# Each key is a normalised user intent; value is the bot's response.
# Extending the bot = adding one key-value pair here. Nothing else changes.
RESPONSES: dict[str, str] = {
    # Greetings
    "hello"         : "Hello! How can I help you today?",
    "hi"            : "Hey there! What can I do for you?",
    "hey"           : "Hey! Feel free to ask me anything.",

    # Identity
    "what is your name"  : "I'm RuleBot — a lightweight rule-based AI assistant.",
    "who are you"        : "I'm RuleBot, built on a fast O(1) dictionary lookup engine.",
    "what can you do"    : ("I can answer questions about myself, tell you the time, "
                            "share a fun fact, or just chat. Try asking!"),

    # Well-being
    "how are you"        : "I'm just code, but I'm running perfectly — thanks for asking!",
    "are you okay"       : "All systems nominal. How about you?",

    # Utility
    "what time is it"    : "__TIME__",          # sentinel — resolved at runtime
    "tell me a joke"     : ("Why do programmers prefer dark mode? "
                            "Because light attracts bugs!"),
    "give me a fun fact" : ("Honey never spoils — archaeologists have found "
                            "3,000-year-old honey in Egyptian tombs still perfectly edible."),

    # Meta / help
    "help"               : "Try: 'hello', 'who are you', 'what time is it', "
                           "'tell me a joke', 'give me a fun fact', or 'exit'.",
    "thank you"          : "You're welcome! Anything else I can help with?",
    "thanks"             : "Happy to help! Let me know if you need anything else.",

    # Farewell (alternative to the hard exit)
    "bye"                : "Goodbye! Have a wonderful day. 👋",
    "goodbye"            : "See you later! Take care. 👋",
}

# Fallback for every input that misses the knowledge base
FALLBACK: str = ("I don't have a rule for that yet. "
                 "Type 'help' to see what I understand, or 'exit' to quit.")


def resolve_response(raw_response: str) -> str:
    """
    Post-process sentinel values that require runtime computation.
    Keeps the knowledge base declarative and free of import side-effects.
    """
    if raw_response == "__TIME__":
        from datetime import datetime
        return f"The current time is {datetime.now().strftime('%H:%M:%S')}."
    return raw_response


def run_chatbot() -> None:
    """
    Main IPO loop.

    INPUT  : raw text from stdin
    PROCESS: sanitise → O(1) dict lookup → sentinel resolution
    OUTPUT : response string printed to stdout
    """
    print("=" * 55)
    print("  RuleBot  |  Rule-Based AI Chatbot  |  O(1) Lookup")
    print("  Type 'help' for commands  •  Type 'exit' to quit")
    print("=" * 55)

    while True:                                     # ── Heartbeat loop ────────

        # ── INPUT phase ───────────────────────────────────────────────────────
        raw_input: str = input("\nYou: ")

        # ── PROCESS phase — sanitisation ──────────────────────────────────────
        clean_input: str = raw_input.lower().strip()  # normalise case + whitespace

        # Exit strategy: checked immediately after sanitisation, before any lookup
        if clean_input == "exit":
            print("Bot: Goodbye! Session terminated. 👋")
            break                                   # clean loop exit

        # O(1) atomic lookup + fallback in a single expression —
        # no if-elif ladder, no linear scan, constant time regardless of KB size
        raw_response: str = RESPONSES.get(clean_input, FALLBACK)

        # ── OUTPUT phase ──────────────────────────────────────────────────────
        print(f"Bot: {resolve_response(raw_response)}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_chatbot()
