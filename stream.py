import asyncio
from anthropic import AsyncAnthropic


async def stream_reply(client: AsyncAnthropic, prompt: str) -> None:
  async with AsyncAnthropic() as client:
    stream = await client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )
    async for event in stream:
      if event.type == "content_block_delta" and event.delta.type == "text_delta":
        print(event.delta.text, end="", flush=True)
    print()


if __name__ == "__main__":
  asyncio.run(
      stream_reply(
          AsyncAnthropic(),
          "Write a short checklist for deploying an async Python service.",
      )
  )
