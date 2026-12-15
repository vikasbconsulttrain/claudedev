import json
import os
from typing import Any

from anthropic import Anthropic


# ---------------------------------------------------------------------------
# 1. Domain Tools 
# ---------------------------------------------------------------------------
MOCK_DOCS = {
    "pgvector": (
        "pgvector adds vector similarity search to PostgreSQL. HNSW indexes speed up "
        "approximate nearest neighbor queries at the cost of higher memory and slower "
        "index builds compared to IVFFlat."
    ),
    "qdrant": (
        "Qdrant is a dedicated vector database written in Rust with payload filtering, "
        "quantization support, and distributed deployment options."
    ),
    "latency_benchmarks": (
        "Internal staging test (1M 768-dim embeddings, ef_search=64): "
        "pgvector HNSW p95=18ms, Qdrant p95=9ms."
    ),
}


def search_docs(query: str, limit: int = 3) -> dict[str, Any]:
    """Search internal notes and technical documentation."""
    terms = [t.lower() for t in query.split() if len(t) > 2]
    scored: list[tuple[int, str, str]] = []
    for doc_id, text in MOCK_DOCS.items():
        haystack = f"{doc_id} {text}".lower()
        score = sum(1 for term in terms if term in haystack)
        if score > 0:
            scored.append((score, doc_id, text))
    scored.sort(key=lambda item: item[0], reverse=True)
    matches = [
        {"id": doc_id, "relevance_score": score, "snippet": text}
        for score, doc_id, text in scored[:limit]
    ]
    return {"query": query, "results": matches}


def compute_delta(baseline_ms: float, candidate_ms: float) -> dict[str, Any]:
    """Compute absolute and percentage latency difference."""
    if baseline_ms <= 0:
        raise ValueError("baseline_ms must be greater than 0")
    diff_ms = round(candidate_ms - baseline_ms, 2)
    pct_change = round(((candidate_ms - baseline_ms) / baseline_ms) * 100, 2)
    return {
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
        "diff_ms": diff_ms,
        "pct_change": pct_change,
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_docs",
        "description": (
            "Search technical notes and benchmark records for a specific topic or system. "
            "Call multiple times with focused queries when researching multiple angles."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords or question to look up.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max number of results to return (1-5).",
                    "default": 3,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "compute_delta",
        "description": (
            "Calculate latency or metric difference between a baseline and candidate value."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "baseline_ms": {"type": "number"},
                "candidate_ms": {"type": "number"},
            },
            "required": ["baseline_ms", "candidate_ms"],
        },
    },
]


def execute_tool(name: str, tool_input: dict[str, Any]) -> str:
    """Dispatch tool calls safely and return a JSON string for tool_result."""
    try:
        if name == "search_docs":
            result = search_docs(
                query=str(tool_input["query"]),
                limit=int(tool_input.get("limit", 3)),
            )
        elif name == "compute_delta":
            result = compute_delta(
                baseline_ms=float(tool_input["baseline_ms"]),
                candidate_ms=float(tool_input["candidate_ms"]),
            )
        else:
            result = {"error": f"Unknown tool: {name}"}
        return json.dumps(result)
    except Exception as exc:
        return json.dumps({"error": f"Tool '{name}' failed: {exc}"})


# ---------------------------------------------------------------------------
# 2. Multi-Step Research & Tool Execution Loop
# ---------------------------------------------------------------------------
class ResearchAgent:
    def __init__(
        self,
        model: str = "claude-haiku-5-5",
        max_steps: int = 8,
    ) -> None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY before running ResearchAgent.")
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.max_steps = max_steps

    def run_research(self, topic: str) -> tuple[str, list[dict[str, Any]]]:
        """Run iterative tool calls until Claude finishes investigating."""
        system_prompt = (
            "You are a technical research specialist. Break the user's question into "
            "targeted sub-queries, call tools to gather facts and exact figures, and "
            "avoid guessing missing numbers. When you have enough evidence, provide a "
            "clear raw findings summary with source IDs."
        )
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"Research this topic thoroughly: {topic}"}
        ]
        trace: list[dict[str, Any]] = []
        raw_findings = ""

        for step in range(1, self.max_steps + 1):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2048,
                system=system_prompt,
                tools=TOOLS,
                messages=messages,
            )

            # Append full assistant content blocks (preserves tool_use blocks)
            messages.append({"role": "assistant", "content": response.content})

            tool_use_blocks = [
                block for block in response.content if block.type == "tool_use"
            ]
            text_blocks = [
                block.text for block in response.content if block.type == "text"
            ]

            if response.stop_reason == "tool_use" and tool_use_blocks:
                tool_results: list[dict[str, Any]] = []
                for block in tool_use_blocks:
                    output_json = execute_tool(block.name, block.input)
                    trace.append(
                        {
                            "step": step,
                            "tool": block.name,
                            "input": block.input,
                            "output": json.loads(output_json),
                        }
                    )
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": output_json,
                        }
                    )
                messages.append({"role": "user", "content": tool_results})
                continue

            raw_findings = "\n".join(text_blocks).strip()
            break
        else:
            raw_findings = (
                "Reached maximum research steps before completion; consolidating "
                "partial findings collected so far."
            )

        return raw_findings, trace

    # -----------------------------------------------------------------------
    # 3. Result Consolidation Pass
    # -----------------------------------------------------------------------
    def consolidate(
        self,
        topic: str,
        raw_findings: str,
        trace: list[dict[str, Any]],
    ) -> str:
        """Synthesize multi-step tool outputs into a concise, structured brief."""
        consolidation_prompt = (
            "Consolidate the research findings and tool execution log into a clean "
            "decision brief. Deduplicate points, keep exact metrics, explicitly flag "
            "any gaps or caveats, and organize with: Executive Summary, Key Findings, "
            "Trade-offs & Gaps, and Recommended Next Steps."
        )
        payload = json.dumps(
            {
                "topic": topic,
                "research_notes": raw_findings,
                "tool_execution_trace": trace,
            },
            indent=2,
        )
        synthesis = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=consolidation_prompt,
            messages=[{"role": "user", "content": payload}],
        )
        return "\n".join(
            block.text for block in synthesis.content if block.type == "text"
        ).strip()

    def execute(self, topic: str) -> dict[str, Any]:
        raw_findings, trace = self.run_research(topic)
        consolidated_report = self.consolidate(topic, raw_findings, trace)
        return {
            "topic": topic,
            "steps_executed": len(trace),
            "trace": trace,
            "report": consolidated_report,
        }


if __name__ == "__main__":
    agent = ResearchAgent(model="claude-haiku-5-5", max_steps=6)
    result = agent.execute(
        "Compare pgvector and Qdrant for semantic search, including p95 latency delta."
    )
    print(result["report"])
