import os
from functools import lru_cache
import anthropic

client = anthropic.Anthropic()

@lru_cache(maxsize=1)
def list_active_models() -> list[str]:
    """Fetch model IDs available to your API key, newest first."""
    models = sorted(
        client.models.list(),
        key=lambda m: m.created_at,
        reverse=True,
    )
    return [m.id for m in models]

def select_claude_model(task_complexity: str, latency_sensitive: bool, budget_priority: bool) -> str:
    """Map business requirements to the newest active model in the right tier."""
    if budget_priority or latency_sensitive:
        tier = "haiku"
    elif task_complexity == "high":
        tier = "sonnet"
    else:
        tier = "haiku"

    # Optional explicit pin via env var (e.g., CLAUDE_HAIKU_MODEL)
    if override := os.getenv(f"CLAUDE_{tier.upper()}_MODEL"):
        return override

    available = list_active_models()
    matches = [m for m in available if tier in m.lower()]
    if not matches:
        raise ValueError(f"No active '{tier}' model found. Available: {available}")
    return matches[0]

def run_task(prompt: str, task_complexity="medium", latency_sensitive=False, budget_priority=False):
    model = select_claude_model(task_complexity, latency_sensitive, budget_priority)
    print(f"Selected model: {model}")

    response = client.messages.create(
        model=model,
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )

    #"".join(
    #    block.text for block in response.content if block.type == "text"
    #).strip()
    return response.content[0].text

print("Available models:", list_active_models())

# Example 1: High-volume support ticket triage (speed & cost matter)
print(run_task("Classify this ticket as Billing, Bug, or Feature: 'App crashes on login.'",
               task_complexity="low", latency_sensitive=True))

# Example 2: Complex architecture review (accuracy matters most)
print(run_task("Design a fault-tolerant multi-region database failover strategy.",
               task_complexity="high"))
