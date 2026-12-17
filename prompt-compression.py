import re
import anthropic

client = anthropic.Anthropic()

def optimize_prompt(raw_instructions: list[str], chunks: list[str], query: str, max_chars: int = 800):
    # 1. Remove redundant/duplicate instructions (preserving order)
    seen = set()
    clean_rules = []
    for rule in raw_instructions:
        normalized = re.sub(r"\s+", " ", rule.strip().lower())
        if normalized and normalized not in seen:
            seen.add(normalized)
            clean_rules.append(rule.strip())

    # 2. Compress system prompt (collapse extra whitespace)
    system_prompt = re.sub(r"\s+", " ", " ".join(clean_rules))

    # 3. Selective context inclusion (score chunks by query keyword overlap)
    query_words = set(re.findall(r"\w+", query.lower()))
    scored = sorted(
        chunks,
        key=lambda c: len(query_words & set(re.findall(r"\w+", c.lower()))),
        reverse=True,
    )

    selected, total_len = [], 0
    for chunk in scored:
        if total_len + len(chunk) <= max_chars:
            selected.append(chunk)
            total_len += len(chunk)

    context = "\n---\n".join(selected)
    return system_prompt, f"Context:\n{context}\n\nQuestion: {query}"

# --- Example Usage ---
rules = [
    "Answer concisely using only the provided context.",
    "  answer concisely using only the provided context. ",  # redundant
    "If unknown, say 'I do not know'.",
]

docs = [
    "Billing: Invoices are generated on the 1st of every month.",
    "Refunds: Full refunds are available within 30 days of purchase.",
    "Support: Our office hours are 9 AM to 5 PM EST, Monday to Friday.",
]

query = "What is the refund policy?"
system_prompt, user_prompt = optimize_prompt(rules, docs, query)

response = client.messages.create(
    model="claude-haiku-5-5", 
    max_tokens=200,
    system=system_prompt,
    messages=[{"role": "user", "content": user_prompt}],
)

print(response.content[0].text)
