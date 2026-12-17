import time
import json
import httpx2
import anthropic

def on_request(request: httpx2.Request):
    # Store start time in request extensions for accurate latency math
    request.extensions["start_time"] = time.perf_counter()

def on_response(response: httpx2.Response):
    response.read()
    latency_ms = (time.perf_counter() - response.request.extensions["start_time"]) * 1000
    body = response.json() if response.content else {}
    usage = body.get("usage", {})

    metric_event = {
        "request_id": response.headers.get("request-id"),
        "status_code": response.status_code,
        "latency_ms": round(latency_ms, 2),
        "model": body.get("model"),
        "stop_reason": body.get("stop_reason"),
        "error_type": body.get("error", {}).get("type"),
        # Token breakdown for cost & cache efficiency tracking
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "cache_read_tokens": usage.get("cache_read_input_tokens", 0),
        "cache_creation_tokens": usage.get("cache_creation_input_tokens", 0),
    }
    print(json.dumps(metric_event))

client = anthropic.Anthropic(
    http_client=anthropic.DefaultHttpxClient(
        event_hooks={"request": [on_request], "response": [on_response]}
    )
)

MODEL = "claude-haiku-5-5"  

STATIC_SYSTEM = [
    {
        "type": "text",
        "text": (
            "You are a concise backend engineering assistant. "
            "Answer directly with no preamble or filler. "
            "Reference policy: [put your large reusable docs/rules here...]"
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

# Example multi-turn call
history = [
    {"role": "user", "content": "What HTTP status code means rate limited?"},
    {"role": "assistant", "content": "429 Too Many Requests."},
    {"role": "user", "content": "Give a 2-line Python retry rule for it."},
]
print(ask_efficiently(history))
