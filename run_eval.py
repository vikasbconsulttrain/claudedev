import csv
import json
from datetime import datetime
import anthropic

client = anthropic.Anthropic()

PROMPT_VERSION = "v1"
MODEL_UNDER_TEST = "claude-haiku-5-5"
JUDGE_MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are a support ticket classifier.
Analyze the ticket inside <ticket> tags and respond ONLY with valid JSON:
{"category": "billing|technical|spam", "summary": "one sentence summary"}"""

def build_user_prompt(row: dict) -> str:
    return f"<ticket>\n{row['ticket_text']}\n</ticket>"
# -----------------------------------------------------------

def extract_text(response) -> str:
    # Safely extract text blocks (skips thinking blocks if present)
    return "".join(
        block.text for block in response.content if block.type == "text"
    ).strip()

def run_prompt(row: dict) -> str:
    response = client.messages.create(
        model=MODEL_UNDER_TEST,
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_prompt(row)}],
    )
    return extract_text(response)

def grade_output(row: dict, output: str) -> dict:
    # 1. Deterministic Code Check (Valid JSON + Exact Category Match)
    try:
        parsed = json.loads(output)
        code_pass = parsed.get("category") == row["expected_category"]
    except json.JSONDecodeError:
        code_pass = False

    # 2. LLM-as-a-Judge Check (Rubric & Nuance Grading)
    judge_prompt = f"""Grade the model output against the criteria.
Input: {row['ticket_text']}
Criteria: {row['criteria']}
Model Output: {output}

Respond ONLY with valid JSON:
{{"judge_pass": true or false, "reason": "brief 1-sentence explanation"}}"""

    judge_resp = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": judge_prompt}],
    )
    try:
        judge_data = json.loads(extract_text(judge_resp))
        judge_pass = bool(judge_data.get("judge_pass", False))
        reason = judge_data.get("reason", "")
    except json.JSONDecodeError:
        judge_pass = False
        reason = "Judge returned invalid JSON"

    overall_pass = code_pass and judge_pass
    return {
        "overall_pass": overall_pass,
        "code_pass": code_pass,
        "judge_pass": judge_pass,
        "reason": reason,
    }

def main():
    with open("test_cases.csv", newline="", encoding="utf-8") as f:
        dataset = list(csv.DictReader(f))

    results = []
    passed_count = 0

    for row in dataset:
        output = run_prompt(row)
        grade = grade_output(row, output)
        if grade["overall_pass"]:
            passed_count += 1

        results.append({
            "id": row["id"],
            "ticket_text": row["ticket_text"],
            "expected_category": row["expected_category"],
            "model_output": output,
            **grade,
        })
        status = "PASS" if grade["overall_pass"] else "FAIL"
        print(f"[{status}] Case {row['id']}: {grade['reason']}")

    score_pct = (passed_count / len(dataset)) * 100
    print(f"\n--- {PROMPT_VERSION} Summary: {passed_count}/{len(dataset)} ({score_pct:.1f}%) ---")

    out_file = f"eval_{PROMPT_VERSION}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved detailed results to {out_file}")

if __name__ == "__main__":
    main()

