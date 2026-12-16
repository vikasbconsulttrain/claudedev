from anthropic import Anthropic

client = Anthropic() 
MODEL = "claude-haiku-5-5"


def ask_claude(prompt: str, system: str = "") -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=300,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


# 1. ZERO-SHOT: General, well-defined tasks (e.g., Executive Summarization)
# No examples needed; clear instructions are enough.
zero_shot_prompt = """
Summarize the following incident update into 2 concise bullet points for executives:

"At 02:14 UTC, a routine database index migration locked the primary orders table, 
causing checkout timeouts for 18% of EU users. Engineers rolled back the migration 
by 02:39 UTC and verified full recovery with zero data loss."
"""

# 2. ONE-SHOT: Enforcing a strict output format (e.g., Structured Data Extraction)
# A single XML-wrapped example establishes the exact JSON schema and field naming.
one_shot_prompt = """
Extract invoice details into valid JSON matching the example format.

<examples>
<example>
Input: "Invoice #INV-104 from Acme Corp dated 2026-03-10 for $450.00 (Net 30)."
Output: {"invoice_id": "INV-104", "vendor": "Acme Corp", "amount": 450.00, "currency": "USD"}
</example>
</examples>

Input: "Please remit €1,290.50 to CloudHost GmbH for Invoice #CH-8821 issued 2026-11-02."
Output:
"""

# 3. FEW-SHOT: Nuanced classification & edge cases (e.g., Support Ticket Routing)
# 3-5 diverse examples teach Claude how to handle multi-issue or ambiguous inputs.
few_shot_prompt = """
Classify the support ticket into ONE label: [billing, technical, account_access].
Return only the label.

<examples>
<example>
Ticket: "My card was charged twice for my April subscription."
Label: billing
</example>
<example>
Ticket: "The export button throws a 500 error whenever I filter by date."
Label: technical
</example>
<example>
Ticket: "I updated my billing email, and now my 2FA codes aren't arriving so I can't log in."
Label: account_access
</example>
</examples>

Ticket: "The mobile app crashed right as I submitted payment, and now I can't sign back in."
Label:
"""

if __name__ == "__main__":
    print("--- ZERO-SHOT (Summarization) ---")
    print(ask_claude(zero_shot_prompt))

    print("\n--- ONE-SHOT (Format Enforcement) ---")
    print(ask_claude(one_shot_prompt, system="Output only valid JSON."))

    print("\n--- FEW-SHOT (Edge-Case Routing) ---")
    print(ask_claude(few_shot_prompt))
