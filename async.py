import asyncio
import os
from anthropic import AsyncAnthropic, APIError


async def ask_claude(client: AsyncAnthropic, prompt: str) -> str:
  message = await client.messages.create(
      model="claude-haiku-5-5",
      max_tokens=512,
      messages=[{"role": "user", "content": prompt}],
  )
  return "".join(
      block.text for block in message.content if getattr(block, "type", None) == "text"
  )


async def main() -> None:
  async with AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY")) as client:
    prompts = [
        "Explain async/await in two sentences.",
        "Give one tip for handling rate limits in Python.",
        "Name three benefits of typed data models.",
    ]
    try:
      results = await asyncio.gather(*(ask_claude(client, p) for p in prompts))
      for prompt, reply in zip(prompts, results):
        print(f"Prompt: {prompt}\nReply: {reply}\n" + "-" * 40)
    except APIError as err:
      print(f"Claude API error: {err}")


if __name__ == "__main__":
  asyncio.run(main())
