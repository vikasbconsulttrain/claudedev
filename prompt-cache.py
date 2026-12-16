import anthropic

client = anthropic.Anthropic()

# Must meet the model's minimum cacheable token threshold (e.g., 512+ tokens on Opus 5.5)
LONG_REFERENCE_DOC = (
    "Company Engineering Handbook & Architecture Standards...\n"
    + ("All services must expose /healthz and /metrics endpoints. " * 120)
)

TOOLS = [
    {
        "name": "query_metrics",
        "description": "Fetch p95 latency and error rates for a service.",
        "input_schema": {
            "type": "object",
            "properties": {"service": {"type": "string"}},
            "required": ["service"],
        },
        # Breakpoint 1: caches all tool definitions above and including this one
        "cache_control": {"type": "ephemeral"},
    }
]


def ask_with_cache(question: str) -> None:
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=512,
        tools=TOOLS,
        system=[
            {
                "type": "text",
                "text": "You are a principal SRE assistant. Answer strictly from the handbook.",
            },
            {
                "type": "text",
                "text": LONG_REFERENCE_DOC,
                # Breakpoint 2: caches tools + system prompt + handbook
                # Optional 1-hour TTL: {"type": "ephemeral", "ttl": "1h"} (default is 5m)
                "cache_control": {"type": "ephemeral"},
            },
        ],
        messages=[{"role": "user", "content": question}],
    )

    usage = response.usage
    print(f"Q: {question}")
    print(
        f"  cache_write={usage.cache_creation_input_tokens} | "
        f"cache_read={usage.cache_read_input_tokens} | "
        f"uncached_input={usage.input_tokens}\n"
    )


if __name__ == "__main__":
    # Turn 1: Writes the prefix to cache (cache_write > 0, cache_read == 0)
    ask_with_cache("What endpoints must every service expose?")

    # Turn 2 (within 5 minutes): Reuses cached prefix (cache_write == 0, cache_read > 0)
    ask_with_cache("Summarize the monitoring requirements in one sentence.")
