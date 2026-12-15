import json
import os
from anthropic import Anthropic

client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
MODEL = "claude-haiku-4-5"

# 1. Define a tool Claude can call during execution
tools = [
    {
        "name": "calculate_margin",
        "description": "Calculate profit margin percentage given revenue and cost.",
        "input_schema": {
            "type": "object",
            "properties": {
                "revenue": {"type": "number", "description": "Total revenue"},
                "cost": {"type": "number", "description": "Total cost"},
            },
            "required": ["revenue", "cost"],
        },
    }
]


def execute_tool(name: str, tool_input: dict) -> str:
    if name == "calculate_margin":
        revenue = tool_input["revenue"]
        cost = tool_input["cost"]
        if revenue <= 0:
            return json.dumps({"error": "Revenue must be greater than zero."})
        profit = revenue - cost
        margin_pct = (profit / revenue) * 100
        return json.dumps(
            {
                "profit": round(profit, 2),
                "margin_percent": round(margin_pct, 2),
            }
        )
    return json.dumps({"error": f"Unknown tool: {name}"})


def run_with_tools(system_prompt: str, user_prompt: str) -> str:
    """Runs a Messages API turn and resolves any tool_use blocks in a loop."""
    messages = [{"role": "user", "content": user_prompt}]

    while True:
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=system_prompt,
            tools=tools,
            messages=messages,
        )

        # If Claude finished without calling tools, extract and return text
        if response.stop_reason != "tool_use":
            return "".join(
                block.text for block in response.content if block.type == "text"
            )

        # Append the assistant's response (including tool_use blocks) unchanged
        messages.append({"role": "assistant", "content": response.content})

        # Execute every requested tool and return tool_result blocks
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result_str = execute_tool(block.name, block.input)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_str,
                    }
                )

        messages.append({"role": "user", "content": tool_results})


def run_workflow(raw_notes: str) -> dict:
    """Step 1: Draft summary + compute metrics. Step 2: Audit & polish."""
    draft = run_with_tools(
        system_prompt=(
            "You are a concise analyst. Use calculate_margin whenever "
            "computing profit or margin. Do not estimate math mentally."
        ),
        user_prompt=f"Summarize these metrics and compute margin:\n{raw_notes}",
    )

    polished = run_with_tools(
        system_prompt=(
            "You are a strict editor. Check the draft against the source notes "
            "for accuracy, tighten prose, and output a crisp executive brief."
        ),
        user_prompt=f"Source notes:\n{raw_notes}\n\nDraft to review:\n{draft}",
    )

    return {"draft": draft, "final_brief": polished}


if __name__ == "__main__":
    notes = "Q3 subscription revenue was $125,000 and infrastructure + support cost was $43,750."
    result = run_workflow(notes)
    print("--- DRAFT ---\n", result["draft"])
    print("\n--- FINAL BRIEF ---\n", result["final_brief"])
