import anthropic

client = anthropic.Anthropic()
MODEL = "claude-haiku-5-5"  

STATIC_SYSTEM = [
    {
        "type": "text",
        "text": (
            "You are a concise backend engineering assistant. "
            "Answer directly with no preamble or filler. "
            "Reference policy: "
        ),
        "cache_control": {"type": "ephemeral"},
    }
]

def trim_history(messages: list[dict], max_turns: int = 4) -> list[dict]:
    """Keep only the most recent N user/assistant pairs to prevent context sprawl."""
    return messages[-(max_turns * 2):]

def ask_efficiently(messages: list[dict], max_tokens: int = 300) -> str:
    trimmed = trim_history(messages, max_turns=4)

    # Measure exact input tokens before sending
    token_check = client.messages.count_tokens(
        model=MODEL,
        system=STATIC_SYSTEM,
        messages=trimmed,
    )
    print(f"Projected input tokens: {token_check.input_tokens}")

    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=STATIC_SYSTEM,
        messages=trimmed,
    )

    u = response.usage
    print(
        f"Usage -> in: {u.input_tokens}, "
        f"cache_write: {u.cache_creation_input_tokens}, "
        f"cache_read: {u.cache_read_input_tokens}, "
        f"out: {u.output_tokens}"
    )
    return "".join(
        block.text for block in response.content if block.type == "text"
    ).strip()

history = [
    {"role": "user", "content": "What HTTP status code means rate limited?"},
    {"role": "assistant", "content": "429 Too Many Requests."},
    {"role": "user", "content": "Give a 2-line Python retry rule for it."},
]
print(ask_efficiently(history))
