import asyncio
import json
import os
import sys
from anthropic import AsyncAnthropic
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL_NAME = "claude-haiku-4-5"
MAX_TOOL_TURNS = 6


async def run_business_assistant(
    prompt: str, server_script: str = "business_server.py"
) -> str:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("Set ANTHROPIC_API_KEY before running the client.")

    anthropic_client = AsyncAnthropic()
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_script],
    )

    async with Client(stdio_client(server_params)) as mcp_client:
        tools_response = await mcp_client.list_tools()
        claude_tools = [
            {
                "name": tool.name,
                "description": tool.description or "",
                "input_schema": tool.input_schema,
            }
            for tool in tools_response.tools
        ]

        messages: list[dict] = [{"role": "user", "content": prompt}]

        for _ in range(MAX_TOOL_TURNS):
            response = await anthropic_client.messages.create(
                model=MODEL_NAME,
                max_tokens=1024,
                tools=claude_tools,
                messages=messages,
            )

            messages.append({"role": "assistant", "content": response.content})

            tool_use_blocks = [
                block for block in response.content if block.type == "tool_use"
            ]

            if not tool_use_blocks or response.stop_reason != "tool_use":
                text_parts = [
                    block.text for block in response.content if block.type == "text"
                ]
                return "\n".join(text_parts).strip()

            tool_results = []
            for tool_call in tool_use_blocks:
                result = await mcp_client.call_tool(
                    tool_call.name, arguments=tool_call.input or {}
                )
                serialized_output = "\n".join(
                    item.text
                    if hasattr(item, "text")
                    else json.dumps(item.model_dump())
                    for item in result.content
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_call.id,
                        "content": serialized_output,
                        "is_error": bool(result.is_error),
                    }
                )

            messages.append({"role": "user", "content": tool_results})

        return "Reached maximum tool-calling turns without a final response."


async def main() -> None:
    query = (
        "Check order ORD-1001, calculate its invoice with an 18% tax rate, "
        "and tell me which SKUs have stock at or below 10."
    )
    answer = await run_business_assistant(query)
    print(answer)


if __name__ == "__main__":
    asyncio.run(main())
