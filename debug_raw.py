import json
import anthropic

client = anthropic.Anthropic()

raw = client.messages.with_raw_response.create(
    model="claude-haiku-5-5",
    max_tokens=512,
    messages=[{"role": "user", "content": "Explain JSON schemas."}],
)

# 1. Inspect sent request headers and exact JSON body
print("--- SENT REQUEST ---")
print("Headers:", dict(raw.http_response.request.headers))
print("Body:", raw.http_response.request.content.decode("utf-8"))

# 2. Inspect response headers (including request-id) and parsed payload
print("\n--- RECEIVED RESPONSE ---")
print("Request ID:", raw.headers.get("request-id"))
message = raw.parse()
print(message.model_dump_json(indent=2))

