import json
from anthropic import Anthropic

client = Anthropic()
MODEL = "claude-haiku-5-5"


def run_worker(system_prompt: str, task: str) -> str:
    """Executes a focused subtask with a dedicated worker persona."""
    resp = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": task}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


WORKERS = {
    "researcher": (
        "You are a concise technical researcher. Return factual bullet points "
        "and note any uncertainties clearly."
    ),
    "critic": (
        "You are a strict reviewer. Find edge cases, security flaws, or "
        "logical gaps in the input, and suggest concrete fixes."
    ),
}

TOOLS = [
    {
        "name": "delegate_task",
        "description": "Assign a focused subtask to a specialist worker agent.",
        "input_schema": {
            "type": "object",
            "properties": {
                "worker": {
                    "type": "string",
                    "enum": list(WORKERS.keys()),
                    "description": "Specialist role to run.",
                },
                "task": {
                    "type": "string",
                    "description": "Clear, self-contained instruction for the worker.",
                },
            },
            "required": ["worker", "task"],
        },
    }
]


def supervise(goal: str, max_steps: int = 6) -> str:
    """Runs the supervisor loop until Claude returns a final text response."""
    messages = [{"role": "user", "content": goal}]

    for _ in range(max_steps):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=(
                "You are a supervisor agent. Break complex requests into focused "
                "subtasks using `delegate_task`, inspect worker results, and "
                "provide the final answer once complete."
            ),
            tools=TOOLS,
            messages=messages,
        )
        messages.append({"role": "assistant", "content": resp.content})

        tool_calls = [b for b in resp.content if b.type == "tool_use"]
        if not tool_calls:
            return "".join(b.text for b in resp.content if b.type == "text")

        tool_results = []
        for call in tool_calls:
            worker = call.input["worker"]
            output = run_worker(WORKERS[worker], call.input["task"])
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": json.dumps({"worker": worker, "result": output}),
                }
            )
        messages.append({"role": "user", "content": tool_results})

    return "Supervisor reached max_steps without finishing."


if __name__ == "__main__":
    answer = supervise(
        "Design a rate-limiting strategy for a public REST API and review its weak spots."
    )
    print(answer)
