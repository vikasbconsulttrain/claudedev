import anthropic

client = anthropic.Anthropic()

def manage_context(messages, max_messages=6, keep_recent=2):
  """Summarizes and prunes older messages when history grows too long."""
  if len(messages) <= max_messages:
    return messages

  to_summarize = messages[:-keep_recent]
  recent = messages[-keep_recent:]

  # Format older turns into plain text for the summary call
  transcript = "\n".join(f"{m['role']}: {m['content']}" for m in to_summarize)

  summary_resp = client.messages.create(
      model="claude-haiku-5-5",
      max_tokens=300,
      messages=[{
          "role": "user",
          "content": (
              "Summarize the key facts, decisions, and context from this"
              f" conversation concisely:\n\n{transcript}"
          ),
      }],
  )
  summary = summary_resp.content[0].text

  # Replace old messages with a single summary turn + recent messages
  pruned_history = [
      {"role": "user", "content": f"[Previous conversation summary]: {summary}"},
      {"role": "assistant", "content": "Understood, I have the context."},
  ]
  return pruned_history + recent


history = []


def chat(user_input):
  global history
  history.append({"role": "user", "content": user_input})

  # Prune & summarize before sending
  history = manage_context(history, max_messages=6, keep_recent=2)

  response = client.messages.create(
      model="claude-haiku-5-5",
      max_tokens=500,
      messages=history,
  )

  reply = "".join(
        block.text for block in response.content if block.type == "text"
    ).strip()
  history.append({"role": "assistant", "content": reply})
  return reply


# Simulate a conversation
print(chat("Hi, I'm building a FastAPI backend with PostgreSQL."))
print(chat("I need to implement JWT authentication with refresh tokens."))
print(chat("Should I store refresh tokens in Redis or Postgres?"))
print(chat("Okay, let's go with Redis. How should I handle token rotation?"))
