from __future__ import annotations

from typing import Any
from nexusai.core.llm import LLMClient
from nexusai.core.models import ResearchRequest


class QueryPlannerAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def plan(self, request: ResearchRequest) -> list[str]:
        if getattr(self.llm, "provider", "demo") == "demo":
            return [request.query, f"{request.query} details", f"{request.query} technical"]

        try:
            payload = await self.llm.complete_json(
                (
                    "You are the Query Planner Agent. Decompose queries into targeted sub-queries. "
                    "CRITICAL: Identify query type (GENERAL_INFO, SPECIFIC, COMPARATIVE).\n\n"
                    "- GENERAL_INFO (e.g. 'tell me about X'): Generate 4-6 BROAD sub-queries (overview, history, demographics, etc.).\n"
                    "- SPECIFIC (e.g. 'what is the GDP'): Generate 2-3 FOCUSED sub-queries for that aspect only.\n"
                    "- COMPARATIVE: Generate parallel sub-queries for each entity.\n\n"
                    "RULES:\n"
                    "- Short, search-engine style queries (3-7 words).\n"
                    "- Never collapse general queries into a single theme.\n"
                    "- Return JSON: {'query_type': '...', 'sub_queries': [...]}"
                ),
                (
                    f"USER QUERY: {request.query}\n\n"
                    "Generate the optimal sub-queries following the planning rules."
                ),
            )
            
            if isinstance(payload, dict) and isinstance(payload.get("sub_queries"), list):
                return [str(q).strip() for q in payload["sub_queries"] if str(q).strip()][:request.max_subqueries]
            
            return [request.query]
        except Exception:
            return [request.query]
